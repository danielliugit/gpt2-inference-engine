"""Stage 2 -- KV cache.

Bottleneck fixed: stage 1 recomputes keys/values for the entire prefix on every
step, even though they never change (causal attention: old tokens never look at
new ones). Why it works: we store each layer's K and V once, then every decode
step only runs the model on the ONE new token and attends to the cached K/V.
Per-token cost drops from O(t) token-forwards to O(1) (+ O(t) attention reads).
The first forward over the prompt ("prefill") fills the cache; the rest is "decode".
Trade-off: memory. The cache costs 2 * layers * seq_len * d_model floats per
sequence (~73 KB/token for GPT-2 fp32), preallocated here for the max length.
"""
import math
import torch
import common

s1 = common.load_stage(1)
layer_norm, mlp = s1.layer_norm, s1.mlp


def new_cache(model, batch, max_len):
    """One contiguous buffer per K and V: [layers, B, heads, max_len, head_dim]."""
    L, H, D = len(model["layers"]), model["n_head"], model["wpe"].shape[1]
    shape = (L, batch, H, max_len, D // H)
    return dict(k=torch.empty(shape, device=common.DEVICE),
                v=torch.empty(shape, device=common.DEVICE))


def attention(q, k, v, start):
    """q: [B,H,T,hd] for positions start..start+T-1; k, v: [B,H,start+T,hd].
    Query i (absolute position start+i) may attend keys 0..start+i."""
    T, S = q.shape[-2], k.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    causal = torch.ones(T, S, dtype=torch.bool, device=q.device).tril(diagonal=start)
    scores = scores.masked_fill(~causal, float("-inf"))
    return scores.softmax(-1) @ v


def forward(model, ids, cache, start):
    """Run only the NEW tokens ids [B, T] (positions start..start+T-1)."""
    B, T = ids.shape
    H = model["n_head"]
    x = model["wte"][ids] + model["wpe"][start:start + T]
    D = x.shape[-1]
    for li, L in enumerate(model["layers"]):
        h = layer_norm(x, L["ln1_w"], L["ln1_b"])
        q, k, v = (h @ L["qkv_w"] + L["qkv_b"]).split(D, dim=-1)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        # Write the new K/V into the cache, then attend over everything so far.
        cache["k"][li, :, :, start:start + T] = k
        cache["v"][li, :, :, start:start + T] = v
        k, v = cache["k"][li, :, :, :start + T], cache["v"][li, :, :, :start + T]
        a = attention(q, k, v, start).transpose(1, 2).reshape(B, T, D)
        x = x + a @ L["proj_w"] + L["proj_b"]
        x = x + mlp(L, layer_norm(x, L["ln2_w"], L["ln2_b"]))
    x = layer_norm(x, model["lnf_w"], model["lnf_b"])
    return x @ model["wte"].T


def load():
    return common.load_model()


@torch.inference_mode()
def generate(model, prompts, max_new, stats):
    outs = []
    for i, (prompt, n) in enumerate(zip(prompts, max_new)):
        cache = new_cache(model, 1, len(prompt) + n)
        stats.kv_bytes = max(stats.kv_bytes, 2 * cache["k"].nbytes)
        ids = torch.tensor([prompt], device=common.DEVICE)
        logits = forward(model, ids, cache, 0)           # prefill: whole prompt once
        out = []
        for step in range(n):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            out.append(nxt.item())
            stats.token(i)
            if step < n - 1:                             # decode: one token at a time
                logits = forward(model, nxt, cache, len(prompt) + step)
        outs.append(out)
    return outs


if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
