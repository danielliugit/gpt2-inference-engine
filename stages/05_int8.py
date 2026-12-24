"""Stage 5 -- INT8 weight-only quantization (hand-written).

Bottleneck fixed: decode at small batch is memory-bandwidth bound -- every step
streams all weights (~500 MB fp32) from DRAM to multiply them by a few vectors.
Why it works: store each weight as int8 plus one fp32 scale per output channel
(symmetric "absmax" quantization: w ~= q * scale, q in [-127, 127]). That is 4x
fewer bytes to move; a fused kernel converts int8 -> float inside the matmul, so
the fp32 weight is never materialized. Activations stay fp32 ("weight-only").
Trade-off: accuracy. Rounding error changes logits slightly, so greedy decoding
eventually picks a different token on near-ties and diverges -- we report the
token match rate instead of asserting equality. Speed depends on having a good
fused int8 kernel; without one, dequantizing on the fly is SLOWER than fp32.
"""
import functools
import torch
import torch.nn.functional as F
import common

s1, s3, s4 = common.load_stage(1), common.load_stage(3), common.load_stage(4)
layer_norm = s1.layer_norm


def quantize(w):
    """w: [out, in] float -> (q int8 [out, in], scale fp32 [out]). One scale per row
    (output channel), so one outlier only hurts its own row."""
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def linear(x, w, b=None):
    """y = x @ W + b. `w` is either an fp tensor [in, out] (GPT-2 layout) or an
    int8 (q [out, in], scale [out]) tuple."""
    if isinstance(w, tuple):
        q, s = w
        if x.device.type == "cpu":   # fused int8 GEMM: dequantizes inside the kernel
            y = torch._weight_int8pack_mm(x.reshape(-1, x.shape[-1]), q, s)
            y = y.view(*x.shape[:-1], -1)
        else:                        # reference path: x @ q^T, then scale each column
            y = (x @ q.T.to(x.dtype)) * s
    else:
        y = x @ w
    return y if b is None else y + b


def embed(model, ids):
    w = model["wte"]
    if isinstance(w, tuple):         # dequantize only the rows we look up
        return w[0][ids].to(torch.float32) * w[1][ids, None]
    return w[ids]


def lm_head(model, x):
    # tied: wte is [vocab, D] = [out, in] already. (Stage 9's draft overrides "head".)
    w = model.get("head", model["wte"])
    return linear(x, w) if isinstance(w, tuple) else x @ w.T


def quantize_model(model):
    for L in model["layers"]:
        for name in ("qkv_w", "proj_w", "fc_w", "out_w"):
            L[name] = quantize(L[name].T.contiguous())   # [in,out] -> [out,in]
    model["wte"] = quantize(model["wte"])   # shared by embedding and lm_head
    return model


def weight_bytes(model):
    ts = [model["wpe"], model["lnf_w"], model["lnf_b"]]
    ts += list(model["wte"]) if isinstance(model["wte"], tuple) else [model["wte"]]
    for L in model["layers"]:
        for v in L.values(): ts += list(v) if isinstance(v, tuple) else [v]
    return sum(t.nbytes for t in ts)


def mlp(L, x):
    return linear(F.gelu(linear(x, L["fc_w"], L["fc_b"]), approximate="tanh"),
                  L["out_w"], L["out_b"])


def forward(model, ids, pos, cache, start, mask, attn=s4.attention):
    """Stage 3/4's forward with every matmul routed through `linear`."""
    B, T = ids.shape
    H = model["n_head"]
    x = embed(model, ids) + model["wpe"][pos]
    D = x.shape[-1]
    for li, L in enumerate(model["layers"]):
        h = layer_norm(x, L["ln1_w"], L["ln1_b"])
        q, k, v = linear(h, L["qkv_w"], L["qkv_b"]).split(D, dim=-1)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        cache["k"][li, :, :, start:start + T] = k
        cache["v"][li, :, :, start:start + T] = v
        k, v = cache["k"][li, :, :, :start + T], cache["v"][li, :, :, :start + T]
        a = attn(q, k, v, mask).transpose(1, 2).reshape(B, T, D)
        x = x + linear(a, L["proj_w"], L["proj_b"])
        x = x + mlp(L, layer_norm(x, L["ln2_w"], L["ln2_b"]))
    return lm_head(model, layer_norm(x, model["lnf_w"], model["lnf_b"]))


def load():
    model = common.load_model()
    before = weight_bytes(model)
    quantize_model(model)
    print(f"[int8] weights {before / 2**20:.0f} MB -> {weight_bytes(model) / 2**20:.0f} MB")
    return model


generate = functools.partial(s3.generate, forward=forward, attn=s4.attention)

if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__], exact=False)
