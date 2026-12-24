"""Stage 3 -- Static batching with padding and attention masks.

Bottleneck fixed: at batch size 1, each decode step streams ALL ~500 MB of weights
from memory to do a single vector-matrix product -- the hardware is mostly idle
waiting on memory. Why it works: run B sequences through the same weights at
once; reading the weights costs about the same, so throughput rises ~B-fold.
Prompts have different lengths, so we LEFT-pad them to a common length, give each
row its own position ids, and mask out pad keys so real tokens never see them.
Trade-off: the batch is "static" -- it runs until its LONGEST request finishes,
wasting compute on finished rows and making queued requests wait (stage 8 fixes
this), and padding wastes cache memory and compute (stage 7 fixes that).
"""
import math
import torch
import common

s1, s2 = common.load_stage(1), common.load_stage(2)
layer_norm, mlp, new_cache = s1.layer_norm, s1.mlp, s2.new_cache


def attention(q, k, v, mask):
    """mask: [B, 1, T, S] bool, True = may attend."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(-1) @ v


def make_mask(valid, start, T):
    """valid: [B, S_total] bool (False = pad). Causal + padding mask for queries
    at positions start..start+T-1 over keys 0..start+T-1. Pad *queries* would see
    no keys at all (softmax of all -inf = NaN), so every query may see itself."""
    S = start + T
    q_pos = torch.arange(start, S, device=valid.device)[:, None]
    k_pos = torch.arange(S, device=valid.device)[None, :]
    mask = (k_pos <= q_pos) & valid[:, None, :S]       # [B, T, S]
    mask |= k_pos == q_pos
    return mask[:, None]                               # broadcast over heads


def forward(model, ids, pos, cache, start, mask, attn=attention):
    """ids, pos: [B, T]. Like stage 2, plus per-row positions and a mask."""
    B, T = ids.shape
    H = model["n_head"]
    x = model["wte"][ids] + model["wpe"][pos]          # per-row position ids
    D = x.shape[-1]
    for li, L in enumerate(model["layers"]):
        h = layer_norm(x, L["ln1_w"], L["ln1_b"])
        q, k, v = (h @ L["qkv_w"] + L["qkv_b"]).split(D, dim=-1)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        cache["k"][li, :, :, start:start + T] = k
        cache["v"][li, :, :, start:start + T] = v
        k, v = cache["k"][li, :, :, :start + T], cache["v"][li, :, :, :start + T]
        a = attn(q, k, v, mask).transpose(1, 2).reshape(B, T, D)
        x = x + a @ L["proj_w"] + L["proj_b"]
        x = x + mlp(L, layer_norm(x, L["ln2_w"], L["ln2_b"]))
    x = layer_norm(x, model["lnf_w"], model["lnf_b"])
    return x @ model["wte"].T


def load():
    return common.load_model()


def pad_batch(prompts, max_new):
    """Left-pad prompts. Returns ids [B,P], pos [B,P], valid [B,P+N], pads [B]."""
    P, N = max(map(len, prompts)), max(max_new)
    pads = torch.tensor([P - len(p) for p in prompts], device=common.DEVICE)
    ids = torch.tensor([[0] * (P - len(p)) + p for p in prompts], device=common.DEVICE)
    pos = (torch.arange(P, device=common.DEVICE) - pads[:, None]).clamp(min=0)
    valid = torch.arange(P + N, device=common.DEVICE)[None, :] >= pads[:, None]
    return ids, pos, valid, pads


@torch.inference_mode()
def generate(model, prompts, max_new, stats, forward=forward, attn=attention):
    outs = [None] * len(prompts)
    for g in range(0, len(prompts), common.MAX_BATCH):   # fixed groups of MAX_BATCH
        idx = list(range(g, min(g + common.MAX_BATCH, len(prompts))))
        ps, ns = [prompts[i] for i in idx], [max_new[i] for i in idx]
        ids, pos, valid, pads = pad_batch(ps, ns)
        P, N = ids.shape[1], max(ns)
        cache = new_cache(model, len(idx), P + N)
        stats.kv_bytes = max(stats.kv_bytes, 2 * cache["k"].nbytes)
        logits = forward(model, ids, pos, cache, 0, make_mask(valid, 0, P), attn)
        out = [[] for _ in idx]
        for step in range(N):                          # until the LONGEST is done
            nxt = logits[:, -1].argmax(-1, keepdim=True)  # [B, 1]
            for b, t in enumerate(nxt[:, 0].tolist()):
                if step < ns[b]:                       # finished rows keep computing
                    out[b].append(t)
                    stats.token(idx[b])
            if step < N - 1:
                start = P + step
                pos = (start - pads)[:, None]
                logits = forward(model, nxt, pos, cache, start,
                                 make_mask(valid, start, 1), attn)
        for b, i in enumerate(idx):
            outs[i] = out[b]
    return outs


if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
