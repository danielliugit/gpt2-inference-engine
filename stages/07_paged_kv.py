"""Stage 7 -- Paged KV cache (simplified vLLM-style block allocator).

Bottleneck fixed: memory. Stages 2-6 reserve one contiguous cache region per
sequence sized for the WORST case (longest prompt + longest output in the batch),
plus left padding. Most of it is never used, and it can't be lent to anyone else.
Why it works: like OS virtual memory, the cache becomes a shared pool of small
fixed-size blocks (16 tokens). Each sequence owns a "block table" listing its
blocks; blocks are allocated only when a sequence actually reaches them and freed
the moment it finishes. Sequences are stored ragged -- no padding at all -- so each
row simply has its own length. Attention gathers a sequence's K/V through its
block table (real vLLM does this gather inside the attention kernel).
Trade-off: an extra indirection (gather) per layer per step and allocator
bookkeeping; internal fragmentation is at most one partial block per sequence.
"""
import torch
import torch.nn.functional as F
import common

s1, s5, s6 = common.load_stage(1), common.load_stage(5), common.load_stage(6)
layer_norm, linear, embed, lm_head = s1.layer_norm, s5.linear, s5.embed, s5.lm_head
BLOCK = 16   # tokens per block


class PagedKV:
    """Pool of KV blocks + a block table and length per sequence id.
    Block 0 is a reserved "null block": idle batch slots read/write it harmlessly."""
    def __init__(self, model, max_len, num_blocks=None):
        H, D = model["n_head"], model["wpe"].shape[1]
        self.max_blocks = -(-max_len // BLOCK)            # block-table width per sequence
        self.num_blocks = num_blocks or common.MAX_BATCH * self.max_blocks + 1
        # Per layer, K and V pools of flat token slots: [num_blocks * BLOCK, H, hd].
        mk = lambda: torch.zeros(self.num_blocks * BLOCK, H, D // H, device=common.DEVICE)
        self.cache = dict(k=[mk() for _ in model["layers"]], v=[mk() for _ in model["layers"]])
        self.block_bytes = sum(t[:BLOCK].nbytes for t in self.cache["k"] + self.cache["v"])
        self.free = list(range(self.num_blocks - 1, 0, -1))   # stack of free block ids
        self.blocks, self.lens = {}, {}   # seq id -> [block ids], tokens cached
        self.peak_used = 0

    def reserve(self, sid, n_tokens):
        """Make sure sequence `sid` owns enough blocks to hold n_tokens."""
        table = self.blocks.setdefault(sid, [])
        while len(table) * BLOCK < n_tokens:
            if not self.free: raise RuntimeError("out of KV blocks")
            table.append(self.free.pop())
        self.peak_used = max(self.peak_used, self.num_blocks - 1 - len(self.free))

    def can_fit(self, n_tokens):
        return len(self.free) >= -(-n_tokens // BLOCK)

    def release(self, sid):
        self.free += self.blocks.pop(sid, [])
        self.lens.pop(sid, None)

    def step(self, fn, model, sids, ids):
        """Run `fn` (forward or compiled decode) on T new tokens for each slot.
        sids: seq id per batch slot (None = idle); ids: list of T-token lists."""
        T = len(ids[0])
        for s in sids:
            if s is not None: self.reserve(s, self.lens.setdefault(s, 0) + T)
        dev, MB = common.DEVICE, self.max_blocks
        table = [(self.blocks[s] + [0] * MB)[:MB] if s is not None else [0] * MB for s in sids]
        lens = [self.lens[s] if s is not None else 0 for s in sids]
        logits = fn(model, torch.tensor(ids, device=dev), torch.tensor(lens, device=dev),
                    torch.tensor(table, device=dev), self.cache)
        for s in sids:
            if s is not None: self.lens[s] += T
        return logits


def forward(model, ids, lens, table, cache):
    """ids [B, T]: each sequence's new tokens, at positions lens[b] .. lens[b]+T-1.
    table [B, MB]: block ids. Works for prefill (B=1, T=prompt) and decode (T=1)."""
    B, T = ids.shape
    H = model["n_head"]
    S = table.shape[1] * BLOCK                           # keys visible through the table
    pos = lens[:, None] + torch.arange(T, device=ids.device)        # [B, T]
    k_pos = torch.arange(S, device=ids.device)
    # logical position -> physical slot in the pool, via the block table
    slot = lambda p: table.gather(1, p // BLOCK) * BLOCK + p % BLOCK
    write, read = slot(pos).flatten(), slot(k_pos.expand(B, S))      # [B*T], [B, S]
    mask = (k_pos[None, None, :] <= pos[:, :, None])[:, None]        # [B, 1, T, S]
    x = embed(model, ids) + model["wpe"][pos]
    D = x.shape[-1]
    for li, L in enumerate(model["layers"]):
        h = layer_norm(x, L["ln1_w"], L["ln1_b"])
        q, k, v = linear(h, L["qkv_w"], L["qkv_b"]).split(D, dim=-1)
        q, k, v = (t.view(B, T, H, D // H) for t in (q, k, v))
        cache["k"][li].index_copy_(0, write, k.reshape(-1, H, D // H))
        cache["v"][li].index_copy_(0, write, v.reshape(-1, H, D // H))
        K = cache["k"][li][read].transpose(1, 2)          # gather pages -> [B, H, S, hd]
        V = cache["v"][li][read].transpose(1, 2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), K, V, attn_mask=mask)
        x = x + linear(a.transpose(1, 2).reshape(B, T, D), L["proj_w"], L["proj_b"])
        x = x + s5.mlp(L, layer_norm(x, L["ln2_w"], L["ln2_b"]))
    return lm_head(model, layer_norm(x, model["lnf_w"], model["lnf_b"]))


# Decode shapes are fixed (MAX_BATCH slots x 1 token x MB blocks), so compile it
# as in stage 6. Prefill varies in length and stays eager.
decode = torch.compile(forward, mode=s6.MODE, dynamic=False)


def load():
    return common.load_model()


def prefill(model, kv, i, prompt):
    """Prefill one sequence on its own -- no padding needed. Returns first token."""
    return kv.step(forward, model, [i], [prompt])[0, -1].argmax().item()


@torch.inference_mode()
def generate(model, prompts, max_new, stats):
    kv = PagedKV(model, max(len(p) + n for p, n in zip(prompts, max_new)))
    outs = [[] for _ in prompts]
    for g in range(0, len(prompts), common.MAX_BATCH):   # still STATIC batching
        slots = list(range(g, min(g + common.MAX_BATCH, len(prompts))))
        slots += [None] * (common.MAX_BATCH - len(slots))
        for i in filter(lambda s: s is not None, slots):
            outs[i].append(prefill(model, kv, i, prompts[i]))
            stats.token(i)
        while True:
            for b, i in enumerate(slots):                # finished -> free its blocks now
                if i is not None and len(outs[i]) >= max_new[i]:
                    kv.release(i)
                    slots[b] = None
            if all(s is None for s in slots): break
            ids = [[outs[i][-1]] if i is not None else [0] for i in slots]
            nxt = kv.step(decode, model, slots, ids)[:, -1].argmax(-1).tolist()
            for i, t in zip(slots, nxt):
                if i is not None:
                    outs[i].append(t)
                    stats.token(i)
    stats.kv_bytes = kv.peak_used * kv.block_bytes
    return outs


if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
