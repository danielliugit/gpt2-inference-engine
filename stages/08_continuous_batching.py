"""Stage 8 -- Continuous batching (iteration-level scheduling).

Bottleneck fixed: static batching waits for the LONGEST request in a batch. In
our workload a 16-token request sits next to a 112-token one, so its slot idles
for ~100 steps, and request #5 can't even start until the whole first batch ends.
Why it works: scheduling decisions happen every decode STEP, not every batch.
Whenever a sequence finishes, its slot and KV blocks are freed and the next
queued request is prefilled into that slot right away, so the batch stays full.
This is cheap only because of stage 7: ragged, paged sequences mean a newcomer
doesn't need to be padded to match the others or get a contiguous region.
Trade-off: a new request's prefill briefly stalls the decode of everyone else
(real systems split prefills into chunks), and the scheduler is more complex
(admission control, and preemption when memory runs out -- here we simply
admit only if the pool has blocks for the prompt).
"""
from collections import deque
import torch
import common

s7 = common.load_stage(7)
load = s7.load


@torch.inference_mode()
def generate(model, prompts, max_new, stats):
    kv = s7.PagedKV(model, max(len(p) + n for p, n in zip(prompts, max_new)))
    outs = [[] for _ in prompts]
    queue = deque(range(len(prompts)))              # waiting requests, FIFO
    slots = [None] * common.MAX_BATCH               # running request per batch slot
    while queue or any(s is not None for s in slots):
        # 1) retire finished sequences: free their slot and their KV blocks
        for b, i in enumerate(slots):
            if i is not None and len(outs[i]) >= max_new[i]:
                kv.release(i)
                slots[b] = None
        # 2) admit waiting requests into free slots (if the pool has room)
        for b in range(len(slots)):
            if slots[b] is None and queue and kv.can_fit(len(prompts[queue[0]]) + 1):
                i = queue.popleft()
                outs[i].append(s7.prefill(model, kv, i, prompts[i]))
                stats.token(i)
                slots[b] = i if len(outs[i]) < max_new[i] else None
                if slots[b] is None: kv.release(i)
        if all(s is None for s in slots): continue
        # 3) one batched decode step for every running sequence (same as stage 7)
        ids = [[outs[i][-1]] if i is not None else [0] for i in slots]
        nxt = kv.step(s7.decode, model, slots, ids)[:, -1].argmax(-1).tolist()
        for i, t in zip(slots, nxt):
            if i is not None:
                outs[i].append(t)
                stats.token(i)
    stats.kv_bytes = kv.peak_used * kv.block_bytes
    return outs


if __name__ == "__main__":
    import sys
    common.main(sys.modules[__name__])
