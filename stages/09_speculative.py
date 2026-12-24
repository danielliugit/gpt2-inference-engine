"""Stage 9 -- Speculative decoding (draft model = DistilGPT-2, int8).

Bottleneck fixed: decode is memory-bound, so the target model costs about the same
to score 1 token or several -- yet we only ever ask it for 1 per step. Why it
works: a cheap draft model guesses K tokens ahead; the target then checks all K
in ONE forward pass (like a mini prefill). Under greedy decoding we keep the
longest prefix where draft == target's argmax, plus the target's own token at
the first mismatch. Every emitted token is the target's argmax given the true
prefix, so the output is EXACTLY the target's -- the draft only affects speed.
Rejected guesses are undone for free: we just roll back each sequence's cache
length (stage 7 paging makes per-sequence lengths cheap). Runs inside stage 8's
continuous batching, each sequence accepting a different number of tokens.
Trade-off: wasted work on rejected tokens; a draft model to store and run; and it
only pays off if acceptance is high AND the draft is much cheaper than the target.
"""
from collections import deque
import torch
import common

s5, s7 = common.load_stage(5), common.load_stage(7)
K = 4             # draft tokens per round
DRAFT_VOCAB = 8192


def load():
    model = common.load_model()          # the target stays fp32: output must match stage 1
    model["draft"] = load_draft()
    return model


def load_draft():
    """DistilGPT-2 (6 layers, same tokenizer), int8 weights from stage 5: draft errors
    can't change the output, so we can make it as cheap as we like. The lm_head
    (768 x 50257) would dominate its cost, so the draft only scores the first 8192
    token ids -- GPT-2's BPE assigns ids in merge order, which roughly tracks
    frequency, so this covers most tokens (a rare one just gets rejected)."""
    draft = s5.quantize_model(common.load_model(common.DISTILGPT2))
    q, s = draft["wte"]
    draft["head"] = (q[:DRAFT_VOCAB], s[:DRAFT_VOCAB])
    return draft


@torch.inference_mode()
def generate(model, prompts, max_new, stats):
    draft = model["draft"]
    max_len = max(len(p) + n for p, n in zip(prompts, max_new)) + K
    kv, dkv = s7.PagedKV(model, max_len), s7.PagedKV(draft, max_len)  # one pool each
    outs = [[] for _ in prompts]
    queue, slots = deque(range(len(prompts))), [None] * common.MAX_BATCH
    generate.proposed = generate.accepted = 0
    while queue or any(s is not None for s in slots):
        for b, i in enumerate(slots):                      # retire (as stage 8)
            if i is not None and len(outs[i]) >= max_new[i]:
                kv.release(i); dkv.release(i); slots[b] = None
        for b in range(len(slots)):                        # admit (as stage 8)
            if slots[b] is None and queue and kv.can_fit(len(prompts[queue[0]]) + K + 1):
                i = queue.popleft()
                outs[i].append(s7.prefill(model, kv, i, prompts[i]))
                dkv.step(s7.forward, draft, [i], [prompts[i]])   # draft needs the prompt too
                stats.token(i)
                slots[b] = i
        if all(s is None for s in slots): continue
        # Invariant: both caches hold every token except the last one emitted.
        live = [i for i in slots if i is not None]
        base = {i: kv.lens[i] for i in live}
        # 1) draft proposes K tokens, one cheap decode step at a time
        guesses, cur = [], [[outs[i][-1]] if i is not None else [0] for i in slots]
        for _ in range(K):
            nxt = dkv.step(s7.decode, draft, slots, cur)[:, -1].argmax(-1)
            guesses.append(nxt.tolist())
            cur = [[t] for t in guesses[-1]]
        guesses = list(zip(*guesses))                      # [slot][K]
        # 2) target scores [last, g1..g_{K-1}] in ONE pass -> its argmax at each spot
        ids = [[outs[i][-1], *guesses[b][:K - 1]] if i is not None else [0] * K
               for b, i in enumerate(slots)]
        target = kv.step(s7.decode, model, slots, ids).argmax(-1).tolist()  # [slot][K]
        # 3) accept the longest matching prefix, then the target's correction
        for b, i in enumerate(slots):
            if i is None: continue
            n = 0
            while n < K and guesses[b][n] == target[b][n]: n += 1
            new = list(guesses[b][:n]) + ([target[b][n]] if n < K else [])
            new = new[:max_new[i] - len(outs[i])]          # don't overshoot the budget
            generate.proposed += K; generate.accepted += n
            outs[i] += new
            stats.token(i, count=len(new))
            # 4) roll back: rejected K/V entries are simply forgotten (overwritten later)
            kv.lens[i] = dkv.lens[i] = base[i] + len(new)
    stats.kv_bytes = kv.peak_used * kv.block_bytes + dkv.peak_used * dkv.block_bytes
    return outs


if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
    print(f"draft acceptance: {generate.accepted / generate.proposed:.1%}")
