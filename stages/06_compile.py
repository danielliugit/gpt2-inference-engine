"""Stage 6 -- torch.compile (+ CUDA graphs on GPU).

Bottleneck fixed: in eager mode every op is a separate Python call -> dispatcher ->
kernel launch, and every elementwise op (bias add, GELU, residual add, layernorm)
makes its own round trip through memory. For a small model at batch 4, that
per-op overhead is a big share of each decode step. Why it works: torch.compile
traces the decode step into one graph, fuses chains of elementwise ops into
single generated kernels, and on GPU "reduce-overhead" mode records the whole step
as a CUDA graph that replays with ONE launch instead of hundreds.
To make that possible the decode step must have STATIC shapes: the cache is
preallocated once at its full length, new K/V are written with index_copy_ at a
tensor index, and attention always spans the whole cache (masked).
Trade-off: compile time (seconds to minutes, paid at warm-up), recompiles if
shapes change, harder debugging; attending over the full padded cache does extra
(masked) work. Prefill has a different shape each time, so it stays eager.
"""
import torch
import torch.nn.functional as F
import common

s1, s3, s5 = common.load_stage(1), common.load_stage(3), common.load_stage(5)
layer_norm, linear, embed, lm_head = s1.layer_norm, s5.linear, s5.embed, s5.lm_head


def forward(model, ids, pos, cache, slots, mask):
    """Like stage 5, but writes K/V at cache positions `slots` ([T] long tensor)
    and attends over the WHOLE cache, so shapes never change between steps."""
    B, T = ids.shape
    H = model["n_head"]
    x = embed(model, ids) + model["wpe"][pos]
    D = x.shape[-1]
    for li, L in enumerate(model["layers"]):
        h = layer_norm(x, L["ln1_w"], L["ln1_b"])
        q, k, v = linear(h, L["qkv_w"], L["qkv_b"]).split(D, dim=-1)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        cache["k"][li].index_copy_(2, slots, k)      # in-place, graph-friendly write
        cache["v"][li].index_copy_(2, slots, v)
        a = F.scaled_dot_product_attention(q, cache["k"][li], cache["v"][li], attn_mask=mask)
        x = x + linear(a.transpose(1, 2).reshape(B, T, D), L["proj_w"], L["proj_b"])
        x = x + s5.mlp(L, layer_norm(x, L["ln2_w"], L["ln2_b"]))
    return lm_head(model, layer_norm(x, model["lnf_w"], model["lnf_b"]))


# "reduce-overhead" = CUDA graphs. On CPU there are no graphs; "default" still fuses.
MODE = "reduce-overhead" if common.DEVICE == "cuda" else "default"
decode = torch.compile(forward, mode=MODE, dynamic=False)


def new_cache(model, batch, max_len):
    """Like stage 2, but one SEPARATE tensor per layer. If all layers were slices of
    one big buffer, compile would treat each in-place write as mutating a view and
    copy the whole buffer every step -- slower than eager."""
    H, D = model["n_head"], model["wpe"].shape[1]
    mk = lambda: torch.zeros(batch, H, max_len, D // H, device=common.DEVICE)
    cache = dict(k=[mk() for _ in model["layers"]], v=[mk() for _ in model["layers"]])
    if common.DEVICE == "cuda":   # CUDA graphs replay fixed addresses: mark cache static
        for t in cache["k"] + cache["v"]: torch._dynamo.mark_static_address(t)
    return cache


def full_mask(valid, start, T):
    """Stage 3's mask, padded with False out to the full cache length."""
    m = s3.make_mask(valid, start, T)
    return F.pad(m, (0, valid.shape[1] - m.shape[-1]), value=False)


def load():
    return common.load_model()   # fp32; wrap with s5.quantize_model() to combine with int8


@torch.inference_mode()
def generate(model, prompts, max_new, stats):
    dev = common.DEVICE
    S = max(map(len, prompts)) + max(max_new)          # one cache size for all groups
    cache = new_cache(model, common.MAX_BATCH, S)
    stats.kv_bytes = sum(t.nbytes for t in cache["k"] + cache["v"])
    outs = [None] * len(prompts)
    for g in range(0, len(prompts), common.MAX_BATCH):
        idx = list(range(g, min(g + common.MAX_BATCH, len(prompts))))
        ps, ns = [prompts[i] for i in idx], [max_new[i] for i in idx]
        ids, pos, _, pads = s3.pad_batch(ps, ns)
        P, N = ids.shape[1], max(ns)
        valid = torch.arange(S, device=dev)[None, :] >= pads[:, None]
        c = cache if len(idx) == common.MAX_BATCH else \
            {k: [t[:len(idx)] for t in ts] for k, ts in cache.items()}  # last, smaller group
        logits = forward(model, ids, pos, c, torch.arange(P, device=dev), full_mask(valid, 0, P))
        out = [[] for _ in idx]
        for step in range(N):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            for b, t in enumerate(nxt[:, 0].tolist()):
                if step < ns[b]:
                    out[b].append(t)
                    stats.token(idx[b])
            if step < N - 1:
                start = P + step
                slots = torch.tensor([start], device=dev)
                logits = decode(model, nxt, (start - pads)[:, None], c, slots,
                                full_mask(valid, start, 1))
        for b, i in enumerate(idx):
            outs[i] = out[b]
    return outs


if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
