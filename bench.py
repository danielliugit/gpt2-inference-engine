"""Benchmark harness: run every stage on the same workload and print a table.

    python bench.py                 # all stages
    python bench.py --stage 7       # stage 7 (+ stage 1 as the baseline/reference)
    python bench.py --stage 6 --profile   # where does the time go?

Each stage runs in its own subprocess so "peak memory" (peak RSS on CPU, peak
allocated on CUDA) and torch.compile caches don't leak between stages. Every
stage gets one untimed warm-up run (compilation, allocator warm-up), then the
best of --repeats timed runs is reported.
"""
import argparse, json, os, resource, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "stages"))
NAMES = {1: "naive", 2: "kv cache", 3: "static batching", 4: "sdpa", 5: "int8 weights",
         6: "torch.compile", 7: "paged kv", 8: "continuous batching", 9: "speculative"}


def child(n, repeats, profile, out_path):
    """Runs inside the subprocess: measure one stage, dump JSON to out_path."""
    import torch, common
    stage, s5 = common.load_stage(n), common.load_stage(5)
    tok = common.Tokenizer()
    prompts = [tok.encode(p) for p, _ in common.REQUESTS]
    max_new = [m for _, m in common.REQUESTS]
    model = stage.load()
    wbytes = s5.weight_bytes(model) + (s5.weight_bytes(model["draft"]) if "draft" in model else 0)
    t = time.perf_counter()
    stage.generate(model, prompts, max_new, common.Stats(len(prompts)))   # warm-up
    warmup = time.perf_counter() - t
    if common.DEVICE == "cuda": torch.cuda.reset_peak_memory_stats()
    best = None
    for _ in range(repeats):
        stats = common.Stats(len(prompts))
        outs = stage.generate(model, prompts, max_new, stats)
        dt = time.perf_counter() - stats.t0
        if best is None or dt < best[0]: best = (dt, stats, outs)
    dt, stats, outs = best
    if profile:
        from torch.profiler import profile as prof, ProfilerActivity
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if common.DEVICE == "cuda" else [])
        with prof(activities=acts, record_shapes=True) as p:
            stage.generate(model, prompts, max_new, common.Stats(len(prompts)))
        key = "cuda_time_total" if common.DEVICE == "cuda" else "self_cpu_time_total"
        print(f"\n=== profile: stage {n} ({NAMES[n]}) ===")
        print(p.key_averages(group_by_input_shape=True).table(
            sort_by=key, row_limit=15, max_name_column_width=40, max_shapes_column_width=50))
    if common.DEVICE == "cuda":
        peak = torch.cuda.max_memory_allocated()
    else:  # ru_maxrss: bytes on macOS, kilobytes on Linux
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    json.dump(dict(stage=n, tok_s=stats.n_tokens / dt, total_s=dt, warmup_s=warmup,
                   ttft_ms=1e3 * sum(stats.first) / len(stats.first),
                   tpot_ms=1e3 * sum(stats.gaps) / max(len(stats.gaps), 1),
                   peak_mb=peak / 2**20, kv_mb=stats.kv_bytes / 2**20, weights_mb=wbytes / 2**20,
                   accept=getattr(stage.generate, "accepted", 0) / max(getattr(stage.generate, "proposed", 0), 1),
                   outs=outs, device=common.DEVICE, threads=torch.get_num_threads()),
              open(out_path, "w"))


def run_stage(n, args):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    cmd = [sys.executable, __file__, "--child", str(n), "--repeats", str(args.repeats), "--out", path]
    if args.profile and (args.stage is None or n == args.stage): cmd.append("--profile")
    print(f"running stage {n} ({NAMES[n]})...", flush=True)
    subprocess.run(cmd, check=True)
    r = json.load(open(path))
    os.unlink(path)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, help="run only this stage (plus stage 1 baseline)")
    ap.add_argument("--profile", action="store_true", help="torch.profiler breakdown")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--child", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args.child, args.repeats, args.profile, args.out)

    import common, torch
    stages = sorted({1, args.stage}) if args.stage else list(NAMES)
    results = [run_stage(n, args) for n in stages]
    ref, base = results[0]["outs"], results[0]["tok_s"]
    print(f"\ndevice={results[0]['device']} threads={results[0]['threads']} torch={torch.__version__} "
          f"requests={len(common.REQUESTS)} new_tokens={sum(n for _, n in common.REQUESTS)} "
          f"max_batch={common.MAX_BATCH}\n")
    print("| stage | technique | tok/s | TTFT (ms) | per-token (ms) | peak mem (MB) | weights (MB) "
          "| KV (MB) | speedup | matches stage 1 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    failed = False
    for r in results:
        rate = common.match_rate(r["outs"], ref)
        same = r["outs"] == ref
        failed |= not same and r["stage"] != 5           # int8 is allowed to differ
        check = "yes" if same else f"{rate:.1%} of tokens"
        if r["accept"]: check += f" (draft accept {r['accept']:.0%})"
        print(f"| {r['stage']} | {NAMES[r['stage']]} | {r['tok_s']:.1f} | {r['ttft_ms']:.0f} | "
              f"{r['tpot_ms']:.2f} | {r['peak_mb']:.0f} | {r['weights_mb']:.0f} | {r['kv_mb']:.1f} | "
              f"{r['tok_s'] / base:.2f}x | {check} |")
    print("\nTTFT = mean over requests, all arriving at t=0 (includes queueing). "
          "per-token = mean gap between a request's consecutive tokens.")
    if failed: sys.exit("FAIL: a stage that must be exact differs from stage 1")


if __name__ == "__main__":
    main()
