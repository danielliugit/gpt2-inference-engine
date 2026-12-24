"""Shared plumbing used by every stage: device, weight loading, tokenizer,
the benchmark workload, timing stats, and the "matches stage 1?" check.

Nothing in here is an optimization -- the model forward pass itself lives in
each stage file so you can diff one stage against the previous one.
"""
import importlib.util, json, re, time
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download, logging as hf_logging
from safetensors.torch import load_file

hf_logging.set_verbosity_error()  # silence the "unauthenticated requests" warning
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPT2 = "openai-community/gpt2"          # 124M params, 12 layers
DISTILGPT2 = "distilbert/distilgpt2"    # 82M params, 6 layers, same tokenizer (draft model)

# The workload: (prompt, number of new tokens). Output lengths vary on purpose,
# like real traffic -- that is what makes static vs continuous batching differ.
REQUESTS = [
    ("The capital of France is", 48),
    ("In a shocking finding, scientists discovered a herd of unicorns", 96),
    ("def fibonacci(n):", 24),
    ("The best way to learn a new language is", 64),
    ("Once upon a time, in a small village by the sea,", 112),
    ("The stock market today", 16),
    ("Machine learning is a field of study that", 80),
    ("My favorite recipe for chocolate chip cookies", 40),
]
MAX_BATCH = 4  # at most this many sequences in flight at once (stages 3+)


def load_model(repo=GPT2):
    """Load HF safetensors into a plain dict of tensors. No nn.Module.
    GPT-2 uses "Conv1D" layers whose weights are stored [in, out], so y = x @ W + b."""
    sd = load_file(hf_hub_download(repo, "model.safetensors"))
    sd = {k.removeprefix("transformer."): v.to(DEVICE) for k, v in sd.items()}
    n_layer = sum(1 for k in sd if k.endswith("ln_1.weight"))
    layers = [dict(
        ln1_w=sd[f"h.{i}.ln_1.weight"], ln1_b=sd[f"h.{i}.ln_1.bias"],
        qkv_w=sd[f"h.{i}.attn.c_attn.weight"], qkv_b=sd[f"h.{i}.attn.c_attn.bias"],
        proj_w=sd[f"h.{i}.attn.c_proj.weight"], proj_b=sd[f"h.{i}.attn.c_proj.bias"],
        ln2_w=sd[f"h.{i}.ln_2.weight"], ln2_b=sd[f"h.{i}.ln_2.bias"],
        fc_w=sd[f"h.{i}.mlp.c_fc.weight"], fc_b=sd[f"h.{i}.mlp.c_fc.bias"],
        out_w=sd[f"h.{i}.mlp.c_proj.weight"], out_b=sd[f"h.{i}.mlp.c_proj.bias"],
    ) for i in range(n_layer)]
    # lm_head is tied to the token embedding (wte), as in the original GPT-2.
    return dict(wte=sd["wte.weight"], wpe=sd["wpe.weight"], lnf_w=sd["ln_f.weight"],
                lnf_b=sd["ln_f.bias"], layers=layers, n_head=12)


class Tokenizer:
    """Minimal GPT-2 byte-level BPE (encode + decode), ~30 lines."""
    # GPT-2's split regex, with \p{L}/\p{N} approximated for Python's `re` module.
    PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""")

    def __init__(self, repo=GPT2):
        self.enc = json.load(open(hf_hub_download(repo, "vocab.json")))
        self.dec = {v: k for k, v in self.enc.items()}
        merges = open(hf_hub_download(repo, "merges.txt")).read().split("\n")[1:-1]
        self.rank = {tuple(m.split()): i for i, m in enumerate(merges)}
        # Map each byte to a printable unicode char (so BPE never sees raw spaces/control bytes).
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs + [256 + i for i in range(256 - len(bs))]
        bs = bs + [b for b in range(256) if b not in bs]
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}
        self.u2b = {v: k for k, v in self.b2u.items()}

    def _bpe(self, word):
        parts = list(word)
        while len(parts) > 1:  # repeatedly merge the lowest-ranked adjacent pair
            pairs = [(self.rank.get(p, 1e9), i) for i, p in enumerate(zip(parts, parts[1:]))]
            r, i = min(pairs)
            if r == 1e9: break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return parts

    def encode(self, text):
        return [self.enc[t] for w in self.PAT.findall(text)
                for t in self._bpe("".join(self.b2u[b] for b in w.encode()))]

    def decode(self, ids):
        return bytes(self.u2b[c] for i in ids for c in self.dec[i]).decode(errors="replace")


def sync():
    if DEVICE == "cuda": torch.cuda.synchronize()


class Stats:
    """Every stage calls stats.token(i) right after request i gets a new token.
    All requests 'arrive' at t0, so TTFT includes queueing behind other requests."""
    def __init__(self, n):
        self.t0 = time.perf_counter()
        self.first, self.last, self.gaps, self.n_tokens = [None] * n, [None] * n, [], 0
        self.kv_bytes = 0  # peak KV-cache bytes actually reserved; stages fill this in

    def token(self, i, count=1):
        sync()
        now = time.perf_counter()
        if self.first[i] is None: self.first[i] = now - self.t0
        else: self.gaps += [(now - self.last[i]) / count] * count
        self.last[i] = now
        self.n_tokens += count


def load_stage(n):
    """Stage files start with a digit ("02_kv_cache.py"), so import them by path."""
    path = next(Path(__file__).parent.glob(f"{n:02d}_*.py"))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def match_rate(outs, ref):
    total = sum(len(r) for r in ref)
    same = sum(a == b for o, r in zip(outs, ref) for a, b in zip(o, r))
    return same / total


def main(stage, exact=True):
    """`python stages/0N_*.py`: run the workload, print outputs, compare to stage 1."""
    tok = Tokenizer()
    prompts = [tok.encode(p) for p, _ in REQUESTS]
    max_new = [n for _, n in REQUESTS]
    model = stage.load()
    stats = Stats(len(prompts))
    outs = stage.generate(model, prompts, max_new, stats)
    dt = time.perf_counter() - stats.t0
    for (p, _), o in zip(REQUESTS, outs):
        print(f"--- {p!r}\n{tok.decode(o)!r}")
    print(f"\n{stats.n_tokens} tokens in {dt:.2f}s = {stats.n_tokens / dt:.1f} tok/s")
    if not Path(stage.__file__).name.startswith("01"):
        s1 = load_stage(1)
        ref = s1.generate(s1.load(), prompts, max_new, Stats(len(prompts)))
        rate = match_rate(outs, ref)
        print(f"token match vs stage 1: {rate:.2%}")
        if exact: assert outs == ref, "output differs from stage 1!"
        print("OK: identical to stage 1" if outs == ref else "NOTE: differs from stage 1")
