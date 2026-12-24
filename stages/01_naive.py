"""Stage 1 -- Naive autoregressive generation (the baseline).

Bottleneck: none fixed yet; this IS the bottleneck. To produce token t we run the
whole model over all t previous tokens, then throw away everything except the
last position's logits. Generating n tokens therefore costs O(n^2) token-forwards
(and O(n^3) attention work), and requests are served one at a time.
Why it's here: it's the simplest correct implementation, so every later stage is
checked against its greedy output.
Trade-off: zero extra memory and trivially correct -- but quadratically slow.
"""
import math
import torch
import torch.nn.functional as F
import common


def layer_norm(x, w, b):
    return F.layer_norm(x, (x.shape[-1],), w, b, eps=1e-5)


def mlp(L, x):
    # GPT-2 uses the tanh approximation of GELU ("gelu_new").
    return F.gelu(x @ L["fc_w"] + L["fc_b"], approximate="tanh") @ L["out_w"] + L["out_b"]


def attention(q, k, v):
    """q, k, v: [B, H, T, hd]. Plain softmax(QK^T / sqrt(d)) V with a causal mask."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    return scores.softmax(-1) @ v


def forward(model, ids):
    """ids: [B, T] token ids -> logits [B, T, vocab]. Recomputes everything."""
    B, T = ids.shape
    H = model["n_head"]
    x = model["wte"][ids] + model["wpe"][:T]          # token + position embeddings
    D = x.shape[-1]
    for L in model["layers"]:
        h = layer_norm(x, L["ln1_w"], L["ln1_b"])
        q, k, v = (h @ L["qkv_w"] + L["qkv_b"]).split(D, dim=-1)
        # [B, T, D] -> [B, H, T, hd]: each head attends independently
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        a = attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + a @ L["proj_w"] + L["proj_b"]           # residual around attention
        x = x + mlp(L, layer_norm(x, L["ln2_w"], L["ln2_b"]))  # residual around MLP
    x = layer_norm(x, model["lnf_w"], model["lnf_b"])
    return x @ model["wte"].T                           # tied lm_head


def load():
    return common.load_model()


@torch.inference_mode()
def generate(model, prompts, max_new, stats):
    """Greedy decoding, one request at a time, full recompute every token."""
    outs = []
    for i, (prompt, n) in enumerate(zip(prompts, max_new)):
        ids = torch.tensor([prompt], device=common.DEVICE)
        for _ in range(n):
            logits = forward(model, ids)                 # re-runs ALL tokens so far
            nxt = logits[:, -1].argmax(-1, keepdim=True)  # greedy: most likely token
            ids = torch.cat([ids, nxt], dim=1)
            stats.token(i)
        outs.append(ids[0, len(prompt):].tolist())
    return outs


if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
