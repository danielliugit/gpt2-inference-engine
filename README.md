# A minimal GPT-2 inference engine, one optimization at a time

GPT-2 small (124M) with a hand-written forward pass (plain tensors, no `nn.Module`,
no `transformers`), built up in nine stages. Each stage file adds **one** technique
on top of the previous one, opens with a docstring explaining the bottleneck it
fixes, and is checked against stage 1's greedy output.

```
stages/
  common.py                  weight loading, BPE tokenizer, workload, timing, checks
  01_naive.py                recompute everything every token
  02_kv_cache.py             + KV cache
  03_static_batching.py      + batches of 4, left padding, attention masks
  04_sdpa.py                 + fused attention (F.scaled_dot_product_attention)
  05_int8.py                 + hand-written int8 weight-only quantization
  06_compile.py              + torch.compile on a static-shape decode step (CUDA graphs on GPU)
  07_paged_kv.py             + paged KV cache with a block allocator (no more padding)
  08_continuous_batching.py  + iteration-level scheduler
  09_speculative.py          + speculative decoding with an int8 DistilGPT-2 draft
bench.py                     runs all stages, prints the table below
```

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python stages/03_static_batching.py   # one stage: prints outputs, checks vs stage 1
```

```bash
.venv/bin/python bench.py                       # all stages
```

```bash
.venv/bin/python bench.py --stage 7 --profile   # stage 7 (+ baseline), torch.profiler breakdown
```

Runs on CPU; uses CUDA automatically if available. Weights are downloaded from the
Hugging Face Hub on first run (`openai-community/gpt2`, `distilbert/distilgpt2`).

**Workload** (`common.REQUESTS`): 8 prompts with output budgets of 16–112 tokens
(480 new tokens total), greedy decoding, at most 4 sequences in flight from stage 3
on. All requests "arrive" at t=0, so TTFT includes time spent queued behind others.

## Results

Actual run of `python bench.py --repeats 3` (Apple M5 CPU, fp32, best of 3 runs after one warm-up):

```
device=cpu threads=4 torch=2.15.0 requests=8 new_tokens=480 max_batch=4
```

| stage | technique | tok/s | TTFT (ms) | per-token (ms) | peak mem (MB) | weights (MB) | KV (MB) | speedup | matches stage 1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | naive | 43.9 | 4964 | 22.94 | 1744 | 475 | 0.0 | 1.00x | yes |
| 2 | kv cache | 135.9 | 1609 | 7.28 | 757 | 475 | 8.8 | 3.09x | yes |
| 3 | static batching | 184.7 | 638 | 12.42 | 809 | 475 | 35.2 | 4.20x | yes |
| 4 | sdpa | 196.2 | 587 | 11.60 | 809 | 475 | 35.2 | 4.47x | yes |
| 5 | int8 weights | 211.4 | 584 | 9.69 | 1270 | 122 | 35.2 | 4.81x | 21.9% of tokens |
| 6 | torch.compile | 174.8 | 658 | 13.09 | 997 | 475 | 35.2 | 3.98x | yes |
| 7 | paged kv | 162.9 | 714 | 14.09 | 982 | 475 | 13.5 | 3.71x | yes |
| 8 | continuous batching | 235.6 | 392 | 14.21 | 983 | 475 | 21.4 | 5.36x | yes |
| 9 | speculative | 276.6 | 373 | 12.21 | 1555 | 556 | 32.1 | 6.30x | yes (draft accept 60%) |

TTFT = mean over requests, all arriving at t=0 (includes queueing). per-token = mean gap between a request's consecutive tokens.

How to read it:

- **Throughput is not monotonic, and that's real.** On this CPU every decode step is
  dominated by streaming weights through the matmuls (see `--profile`: ~80% `aten::mm`,
  with the 768×50257 lm_head alone ~30%). Stages that attack *that* (KV cache, batching,
  int8, continuous batching, speculation) win. Stages built for GPU overheads
  (torch.compile, which is mainly a GPU win) or for memory (paging) cost a bit of speed here.
- **Per-token latency rises when batching starts** (7 → 12 ms): each step serves 4
  sequences, so each one waits longer between its own tokens, but the system emits ~4×
  more tokens per step. That is the usual throughput-vs-latency trade.
- **TTFT** falls from 5 s to 0.37 s, mostly from not queueing behind other requests
  (batching, then continuous batching).
- **Peak memory** for stages 5 and 9 includes the fp32 weights held briefly while
  quantizing at load time; steady-state weights are in the *weights* column
  (122 MB int8; 475 MB target + 81 MB int8 draft for stage 9).

## The stages

**1. Naive.** To produce each new token, the full model runs over the whole
sequence so far, and only the last position's logits are kept. Generating *n*
tokens therefore costs O(n²) token-forwards, and requests are served one at a time.
It is the slowest stage but it is obviously correct, so it serves as the
reference: every other stage must reproduce its greedy tokens.

**2. KV cache.** Causal attention means old tokens never attend to new ones, so
their keys and values never change. We compute them once, store them per layer
in a preallocated buffer, and from then on each decode step runs the model on
**one** token that attends to the cache. The first pass over the prompt
("prefill") fills the cache. Cost: ~73 KB of cache per token in fp32. This is the
single biggest win, and it turns decoding from compute-heavy into memory-bound:
each step now mostly streams ~475 MB of weights to multiply them by one vector.

**3. Static batching.** Because a decode step is memory-bound, running 4
sequences through the weights costs about as much as running 1. Prompts of
different lengths are left-padded to a common length. Each row gets its own
position ids, and a boolean mask hides pad keys; pad *queries* are allowed to see
themselves so softmax never sees an all-masked row (which would give NaN). The
catch is that the batch runs until its **longest** member finishes. In this
workload a 16-token request shares a batch with a 112-token one, so a slot sits
idle for most of the batch, and requests 5–8 wait for the whole first batch.

**4. Fused attention (SDPA).** Our attention was 5 separate ops, each writing a
full [B, H, T, S] score matrix to memory. `F.scaled_dot_product_attention` fuses
them into one flash-style kernel that never materializes the scores. For GPT-2 at
these short lengths attention is a small share of the time (the weight matmuls
dominate), so the gain here is small. It grows with sequence length, and on GPU
it is what makes long contexts feasible.

**5. INT8 weight-only quantization.** Since decode streams the weights every step,
smaller weights mean faster steps. Each weight matrix is stored as int8 plus one
fp32 scale per output channel (`w ≈ q · absmax/127`), cutting weights from 475 MB
to 122 MB. Activations stay fp32. The tied embedding / lm_head matrix is quantized
too: embedding lookups dequantize just the rows they need. The matmul uses
PyTorch's fused int8 GEMM on CPU (`torch._weight_int8pack_mm`, which dequantizes
inside the kernel). An unfused "dequantize then matmul" is *slower* than fp32,
which is the classic trap. The cost is accuracy: when given stage 1's exact
sequence, the int8 model picks the same next token **92.7%** of the time. Under
free-running greedy decoding, though, one flipped near-tie changes everything
after it, so the positional match rate is much lower. That's why this is the one
stage we report rather than assert, and why the later stages go back to fp32
weights (`s5.quantize_model(model)` combines it with any of them).

**6. torch.compile (+ CUDA graphs).** Eager PyTorch pays Python and dispatcher
overhead on every op, plus a memory round trip for each elementwise op. On GPU it
also pays a kernel launch per op, which for a small model can take longer than
the math. Compiling the decode step fuses elementwise chains. On GPU,
`mode="reduce-overhead"` also captures the whole step as a CUDA graph replayed
with one launch. That requires **static shapes**: the cache is allocated once at
full length, new K/V are written with `index_copy_` at a tensor index, and
attention always spans the whole (masked) cache. Two lessons from building it:
(1) the cache must be one tensor per layer, because writing into slices of one
big buffer made Inductor copy the entire cache every step (2× slower than eager);
(2) on this CPU the decode step is already ~80% weight matmuls with little
per-op overhead, so compile has almost nothing to remove and comes out slightly
*slower* than eager stage 4, because attending over the full padded cache adds
work. Expect the opposite on a GPU, where launch overhead dominates small-batch
decode.

**7. Paged KV cache.** Stages 2–6 reserve a contiguous worst-case region per
sequence (longest prompt + longest output in the batch, plus padding), and that
memory can't be lent to anyone else. Here the cache is a shared pool of 16-token
blocks. Each sequence has a *block table*; blocks are allocated only when a
sequence reaches them and are returned the moment it finishes. Sequences are
stored ragged, so **padding disappears**: each sequence is prefilled on its own,
and the batched decode just gives every row its own length. Attention gathers a
row's K/V through its block table (vLLM does this gather inside the attention
kernel). Block 0 is a "null block" that idle batch slots read and write
harmlessly, which keeps decode shapes static so it stays compiled. Peak KV memory
falls from 35 MB to 13.5 MB on this workload. Speed is roughly flat: the gather
adds work, and prefill is no longer batched.

**8. Continuous batching.** This stage changes only *when* requests join the batch.
Instead of fixed groups, the scheduler decides every decode step: retire finished
sequences (freeing their slot and blocks), prefill waiting requests into free
slots, then run one batched decode step. The batch stays full, so short requests
no longer hold a slot hostage and queued requests start as soon as anything
finishes. Mean TTFT drops sharply. This is cheap only because of stage 7: a
newcomer needs no padding and no contiguous region. Trade-offs: a newcomer's
prefill stalls everyone's decode for a moment (real engines use chunked prefill),
and a real scheduler needs preemption for when the pool runs out (we just check
for free blocks at admission).

**9. Speculative decoding.** A step of the 124M target costs about the same
whether it scores 1 token or 4, because it is memory-bound. So a cheap draft model
proposes K=4 tokens, and the target scores them all in **one** forward pass. We
keep the longest prefix where the draft agrees with the target's argmax, plus the
target's own token at the first disagreement. Every emitted token is therefore
the target's greedy choice and the output is **exactly** stage 1's; the draft only
changes speed. Rejected tokens are undone by resetting that sequence's cache
length, and it runs inside stage 8's scheduler with each sequence accepting a
different number of tokens. The draft is DistilGPT-2 (6 layers, same tokenizer).
Since draft mistakes can't corrupt the output, we make it as cheap as possible:
int8 weights from stage 5, and an lm_head restricted to the first 8,192 token ids
(GPT-2's BPE ids follow merge order, which roughly tracks frequency; similar to
the FR-Spec idea). That matters because the 768×50257 lm_head is ~40% of a small
model's per-token cost. Measured on this machine: K=4 with the 8k head gives
~271 tok/s, the full-vocab draft only ~225 tok/s, K=2 is ~182, and K=6 is ~199 (too
many rejected guesses). The trade-off: if acceptance falls or the draft isn't
much cheaper than the target, speculative decoding is a net loss.

## Notes and caveats

- **Exactness.** Stages 2–4 and 6–9 produce token-for-token the same output as stage
  1 here (fp32 throughout). In general, batching, fused kernels and compilation
  reorder floating-point sums, so a near-tie *could* flip on some other prompt.
  That would be a real limitation of "identical output" claims, not a bug.
- **CPU vs GPU.** These numbers are from an Apple M5 CPU (4 PyTorch threads). On a
  GPU, expect batching, torch.compile/CUDA graphs and SDPA to matter much more, and
  int8 to depend on the kernel used. The CUDA paths are written but were not run
  for this README.
- **Peak memory** is the process's peak RSS on CPU (it includes the Python/PyTorch
  runtime and transient buffers such as the 50257-wide logits; stage 1's
  full-sequence logits are why it's highest) and `max_memory_allocated` on CUDA.
  *KV (MB)* is the cache actually reserved: the contiguous buffers in stages 2–6,
  and peak blocks in use for stages 7–9 (the pool itself is preallocated; this is
  the size it would need to be).
- **int8 + later stages.** Stages 6–9 run fp32 so their outputs can be asserted
  exactly; their matmuls go through stage 5's `linear`, so quantized weights
  drop in unchanged.
