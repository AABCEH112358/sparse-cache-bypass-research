"""
Unattended pipeline for one model size:
  1. learning-rate sweep        (short runs from the same start, pick the best)
  2. train 100,000 steps        at the best learning rate
  3. decay sweep                (continue 50,000 steps at each candidate decayed rate, keep the best)
                                -> the dense model, 150,000 steps in total
  4. gradual pruning            (prune a little, fine-tune, repeat), plus a dense control model
  5. traces                     (every memory access of the forward pass, through the cache simulator)

Usage (from the folder that holds names.txt, trace_engine.py and this file):
  python3 pipeline.py --hidden 300  --tag small --sparsities 0.5 0.7 0.9 0.95 --batches 1 2 4 8 16
  python3 pipeline.py --hidden 1536 --tag large --sparsities 0.9 0.95 0.98 --batches 1 2 4

  Add --smoke to run a tiny version first (a couple of minutes) to check everything works.

Everything is written to runs/<tag>/ . If the script is stopped or crashes, run the same command again:
each stage whose output already exists is skipped, so it resumes where it left off.
"""
import argparse, json, math, os, random, sys, time

import torch
import torch.nn.functional as F

import trace_engine as te

# ----------------------------------------------------------------------------------------------
p = argparse.ArgumentParser()
p.add_argument("--hidden", type=int, required=True)
p.add_argument("--tag", required=True)
p.add_argument("--sparsities", type=float, nargs="+", required=True)
p.add_argument("--batches", type=int, nargs="+", required=True)
p.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = PyTorch default)")
p.add_argument("--smoke", action="store_true", help="tiny version to check the pipeline end to end")
args = p.parse_args()

if args.threads:
    torch.set_num_threads(args.threads)

SMOKE = args.smoke
S = (lambda full, smoke: smoke if SMOKE else full)

BLOCK = 5            # characters of context
EMB = 10             # embedding size
BATCH = 64           # training minibatch
SEED = 2147483647

SWEEP_LRS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
SWEEP_STEPS = S(10_000, 200)
TRAIN_STEPS = S(100_000, 1_000)
DECAY_STEPS = S(50_000, 500)
DECAY_FACTORS = [3, 10, 30, 100]                       # candidate decayed rates: lr/3, lr/10, lr/30, lr/100
REC_STEPS = S(4_000, 150)                         # fine-tune after each pruning step
POLISH_STEPS = S(6_000, 150)                      # final fine-tune before saving a level
N_TRACE_BATCHES = S(3, 1)
BATCHES = args.batches if not SMOKE else args.batches[:2]

BASE_LEVELS = [0.20, 0.35, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98]
TARGETS = sorted(args.sparsities)
LEVELS = sorted(set([l for l in BASE_LEVELS if l <= max(TARGETS)] + TARGETS))

OUT = os.path.join("runs", args.tag + ("_smoke" if SMOKE else ""))
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {s}", flush=True)
    LOG.write(f"[{stamp}] {s}\n")
    LOG.flush()


def path(name):
    return os.path.join(OUT, name)


def save_json(obj, name):
    with open(path(name), "w") as f:
        json.dump(obj, f, indent=1)


def load_json(name):
    with open(path(name)) as f:
        return json.load(f)


log("=" * 70)
log(f"pipeline start  tag={args.tag}  hidden={args.hidden}  targets={TARGETS}  batches={BATCHES}"
    f"  smoke={SMOKE}  threads={torch.get_num_threads()}")

# ----------------------------------------------------------------------------------------------
# data (same construction and split as research_mlp_dense.py)
words = open("names.txt").read().splitlines()
chars = sorted(list(set("".join(words))))
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}


def build_dataset(ws):
    xs, ys = [], []
    for w in ws:
        context = [0] * BLOCK
        for ch in w + ".":
            ix = stoi[ch]
            xs.append(context)
            ys.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(xs), torch.tensor(ys)


random.seed(42)
random.shuffle(words)
n1, n2 = int(0.8 * len(words)), int(0.9 * len(words))
Xtr, Ytr = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xte, Yte = build_dataset(words[n2:])
log(f"data: train {len(Xtr):,}  dev {len(Xdev):,}  test {len(Xte):,}")


# ----------------------------------------------------------------------------------------------
# model helpers
def init_params(seed=SEED):
    """Scaled initialization (Kaiming-style for tanh) so the wide model does not start saturated."""
    g = torch.Generator().manual_seed(seed)
    h = args.hidden
    fan_in = BLOCK * EMB
    return {
        "C": torch.randn((27, EMB), generator=g),
        "W1": torch.randn((fan_in, h), generator=g) * (5 / 3) / math.sqrt(fan_in),
        "b1": torch.randn(h, generator=g) * 0.01,
        "W2": torch.randn((h, 27), generator=g) * 0.01,
        "b2": torch.zeros(27),
    }


def n_params(P):
    return sum(v.nelement() for v in P.values())


def forward(P, X):
    emb = P["C"][X]
    h = torch.tanh(emb.view(emb.shape[0], -1) @ P["W1"] + P["b1"])
    return h @ P["W2"] + P["b2"]


@torch.no_grad()
def evaluate(P, X, Y, chunk=50_000):
    total, n = 0.0, 0
    for i in range(0, len(X), chunk):
        logits = forward(P, X[i:i + chunk])
        total += F.cross_entropy(logits, Y[i:i + chunk], reduction="sum").item()
        n += len(X[i:i + chunk])
    return total / n


def train(P, steps, lr, masks=None, seed=0, label=""):
    """Minibatch SGD. If masks are given, pruned weights are pinned at zero after every update."""
    P = {k: v.clone().requires_grad_(True) for k, v in P.items()}
    params = list(P.values())
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    report = max(steps // 5, 1)
    for i in range(steps):
        ix = torch.randint(0, Xtr.shape[0], (BATCH,), generator=gen)
        loss = F.cross_entropy(forward(P, Xtr[ix]), Ytr[ix])
        for q in params:
            q.grad = None
        loss.backward()
        with torch.no_grad():
            for q in params:
                q += -lr * q.grad
            if masks is not None:
                P["W1"] *= masks[0]
                P["W2"] *= masks[1]
        if i == 199 and steps > 2_000:
            per = (time.time() - t0) / 200
            log(f"   {label}: {per * 1000:.1f} ms/step -> this run ~{per * steps / 60:.1f} min")
        if (i + 1) % report == 0:
            log(f"   {label}: step {i + 1:>7,}/{steps:,}  minibatch loss {loss.item():.4f}")
    return {k: v.detach() for k, v in P.items()}


def layer_mask(W, s):
    """Keep the largest (1 - s) fraction of this matrix's weights by magnitude."""
    a = W.abs().flatten()
    k = int(round(s * a.numel()))
    if k <= 0:
        return torch.ones_like(W)
    threshold = torch.kthvalue(a, k).values                   # exact quantile, works for large tensors
    return (W.abs() > threshold).float()


def make_masks(P, s):
    """Per-layer magnitude pruning: each weight matrix is pruned to the same sparsity s.
    (A single global threshold strips the output layer almost bare, because W2 is much smaller.)"""
    return layer_mask(P["W1"], s), layer_mask(P["W2"], s)


def sparsity_of(P):
    z = (P["W1"] == 0).sum().item() + (P["W2"] == 0).sum().item()
    return z / (P["W1"].nelement() + P["W2"].nelement())


def save_model(P, name, M1=None, M2=None, extra=None):
    M1 = torch.ones_like(P["W1"]) if M1 is None else M1
    M2 = torch.ones_like(P["W2"]) if M2 is None else M2
    torch.save({**P, "M1": M1, "M2": M2, "block_size": BLOCK, "itos": itos, **(extra or {})}, path(name))


def load_model(name):
    ck = torch.load(path(name), weights_only=False)
    return {k: ck[k] for k in ["C", "W1", "b1", "W2", "b2"]}, ck


T_START = time.time()

# ----------------------------------------------------------------------------------------------
# 1. learning-rate sweep
if os.path.exists(path("sweep_lr.json")):
    sweep_lr = load_json("sweep_lr.json")
    log(f"[1] skip: learning-rate sweep done, best lr = {sweep_lr['best']}")
else:
    log(f"[1] learning-rate sweep: {SWEEP_LRS}, {SWEEP_STEPS:,} steps each")
    P0 = init_params()
    log(f"    model has {n_params(P0):,} parameters")
    rows = []
    for lr in SWEEP_LRS:
        P = train(P0, SWEEP_STEPS, lr, seed=1, label=f"sweep lr={lr}")
        d = evaluate(P, Xdev, Ydev)
        d = d if math.isfinite(d) else float("inf")
        rows.append({"lr": lr, "dev": d})
        log(f"    lr={lr:<5}  dev loss {d:.4f}")
    best = min(rows, key=lambda r: r["dev"])["lr"]
    sweep_lr = {"steps": SWEEP_STEPS, "rows": rows, "best": best}
    save_json(sweep_lr, "sweep_lr.json")
    log(f"    best lr = {best}")
LR1 = sweep_lr["best"]

# ----------------------------------------------------------------------------------------------
# 2. main training
if os.path.exists(path("ckpt_main.pt")):
    log("[2] skip: main training done")
    P_main, _ = load_model("ckpt_main.pt")
else:
    log(f"[2] main training: {TRAIN_STEPS:,} steps at lr {LR1}")
    P_main = train(init_params(), TRAIN_STEPS, LR1, seed=2, label="main")
    save_model(P_main, "ckpt_main.pt")
    log(f"    dev loss after main training {evaluate(P_main, Xdev, Ydev):.4f}")

# ----------------------------------------------------------------------------------------------
# 3. decay sweep -> dense model
if os.path.exists(path("dense.pt")):
    sweep_decay = load_json("sweep_decay.json")
    P_dense, _ = load_model("dense.pt")
    log(f"[3] skip: decay sweep done, best decayed lr = {sweep_decay['best']}")
else:
    cands = [LR1 / f for f in DECAY_FACTORS]
    log(f"[3] decay sweep: continue {DECAY_STEPS:,} steps at each of {[round(c, 5) for c in cands]}")
    rows, best_P, best_dev = [], None, float("inf")
    for c in cands:
        P = train(P_main, DECAY_STEPS, c, seed=3, label=f"decay lr={c:.5f}")
        d = evaluate(P, Xdev, Ydev)
        rows.append({"lr": c, "dev": d})
        log(f"    decayed lr={c:.5f}  dev loss {d:.4f}")
        if d < best_dev:
            best_dev, best_P = d, P
    best = min(rows, key=lambda r: r["dev"])["lr"]
    sweep_decay = {"steps": DECAY_STEPS, "rows": rows, "best": best, "lr1": LR1}
    save_json(sweep_decay, "sweep_decay.json")
    P_dense = best_P
    save_model(P_dense, "dense.pt")
    log(f"    dense model: dev {best_dev:.4f}  test {evaluate(P_dense, Xte, Yte):.4f}")
LR2 = sweep_decay["best"]
LR_REC = LR1 / 2          # fine-tuning rate after each pruning step

# ----------------------------------------------------------------------------------------------
# 4. gradual pruning (+ dense control with the same extra training)
if os.path.exists(path("pruning.json")):
    pruning = load_json("pruning.json")
    log("[4] skip: pruning done")
else:
    log(f"[4] gradual pruning through {LEVELS}; {REC_STEPS:,} steps at lr {LR_REC} after each step,"
        f" {POLISH_STEPS:,} at lr {LR2} before saving")
    rows = []
    ctrl_steps = len(LEVELS) * REC_STEPS
    P_ctrl = train(P_dense, ctrl_steps, LR_REC, seed=100, label="dense control")
    P_ctrl = train(P_ctrl, POLISH_STEPS, LR2, seed=101, label="dense control polish")
    save_model(P_ctrl, "dense_ft.pt", extra={"sparsity": 0.0})
    rows.append({"name": "dense_ft", "s": 0.0, "actual": 0.0, "oneshot_dev": None,
                 "dev": evaluate(P_ctrl, Xdev, Ydev), "train": evaluate(P_ctrl, Xtr, Ytr),
                 "test": evaluate(P_ctrl, Xte, Yte), "W1_kept": 1.0, "W2_kept": 1.0})
    log(f"    dense control  dev {rows[-1]['dev']:.4f}  test {rows[-1]['test']:.4f}")

    P_run = {k: v.clone() for k, v in P_dense.items()}
    for k, s in enumerate(LEVELS):
        M1, M2 = make_masks(P_run, s)
        P_run["W1"] *= M1
        P_run["W2"] *= M2
        P_run = train(P_run, REC_STEPS, LR_REC, masks=(M1, M2), seed=k, label=f"prune {s:.0%}")
        log(f"    level {s:.0%}  dev {evaluate(P_run, Xdev, Ydev):.4f}"
            f"  W1 kept {M1.mean().item():.1%}  W2 kept {M2.mean().item():.1%}")
        if s in TARGETS:
            P = train(P_run, POLISH_STEPS, LR2, masks=(M1, M2), seed=1000 + k, label=f"polish {s:.0%}")
            o1, o2 = make_masks(P_dense, s)
            one = {kk: v.clone() for kk, v in P_dense.items()}
            one["W1"] *= o1
            one["W2"] *= o2
            name = f"pruned_{int(round(s * 100))}.pt"
            save_model(P, name, M1, M2, extra={"sparsity": s})
            rows.append({"name": name[:-3], "s": s, "actual": sparsity_of(P),
                         "oneshot_dev": evaluate(one, Xdev, Ydev),
                         "dev": evaluate(P, Xdev, Ydev), "train": evaluate(P, Xtr, Ytr),
                         "test": evaluate(P, Xte, Yte),
                         "W1_kept": M1.mean().item(), "W2_kept": M2.mean().item()})
            log(f"    saved {name}: dev {rows[-1]['dev']:.4f}  test {rows[-1]['test']:.4f}")
    pruning = {"levels": LEVELS, "rec_steps": REC_STEPS, "polish_steps": POLISH_STEPS,
               "lr_rec": LR_REC, "lr_polish": LR2, "rows": rows}
    save_json(pruning, "pruning.json")

log("    model        target  actual   dev     test    perplexity  W1 kept  W2 kept")
for r in pruning["rows"]:
    log(f"    {r['name']:<12} {r['s']:>5.0%}  {r['actual']:>6.1%}  {r['dev']:.4f}  {r['test']:.4f}"
        f"  {math.exp(r['test']):>8.2f}   {r['W1_kept']:>6.1%}  {r['W2_kept']:>6.1%}")

# ----------------------------------------------------------------------------------------------
# 5. traces through the cache, detector and oracle
CACHE = dict(num_lines=256, associativity=4, block_size=64, replacement="LRU")
HIT_CYC, MISS_CYC = 1, 100
if os.path.exists(path("traces.json")):
    log("[5] skip: traces done")
    traces = load_json("traces.json")
else:
    log(f"[5] traces: batches {BATCHES}, {N_TRACE_BATCHES} consecutive batches each, cache {CACHE}")
    files = [("dense", "dense_ft.pt")] + [(f"{int(round(s * 100))}%", f"pruned_{int(round(s * 100))}.pt")
                                          for s in TARGETS]
    Xtest = Xte.tolist()
    results, checks = [], []
    for name, fn in files:
        _, ck = load_model(fn)
        P = {k: ck[k].tolist() for k in ["C", "W1", "b1", "W2", "b2", "M1", "M2"]}
        P["block_size"] = BLOCK
        for fmt in (["dense"] if name == "dense" else ["gather", "csr"]):
            ctx = Xtest[:4]
            _, lg, _ = te.make_trace(P, fmt, 4, [ctx])
            ref = te.reference_logits(P, ctx, sparse=(fmt != "dense"))
            err = max(abs(a - b) for ra, rb in zip(lg, ref) for a, b in zip(ra, rb))
            checks.append({"model": name, "format": fmt, "max_err": err})
            if err > 1e-6:
                raise SystemExit(f"executor mismatch for {name}/{fmt}: {err}")
            for B in BATCHES:
                t0 = time.time()
                batches = [Xtest[k * B:(k + 1) * B] for k in range(N_TRACE_BATCHES)]
                trace, _, _ = te.make_trace(P, fmt, B, batches)
                w_share = sum(1 for t in trace if t[2] == "weight") / len(trace)
                for mode in ["baseline", "detector", "oracle"]:
                    r = te.run_mixed(trace, mode, **CACHE)
                    hits = r["overall"] * len(trace)
                    results.append({
                        "model": name, "format": fmt, "batch": B, "mode": mode,
                        "act": r["per_label"].get("act", 0.0), "weight": r["per_label"].get("weight", 0.0),
                        "overall": r["overall"], "bypassed": r["bypassed"], "accesses": len(trace),
                        "weight_share": w_share,
                        "cycles_per_example": (hits * HIT_CYC + (len(trace) - hits) * MISS_CYC)
                                              / (B * N_TRACE_BATCHES)})
                del trace
                log(f"    {name:>6} {fmt:<6} B={B:<3} done in {time.time() - t0:.0f}s")
    traces = {"cache": CACHE, "n_batches": N_TRACE_BATCHES, "cycles": [HIT_CYC, MISS_CYC],
              "checks": checks, "results": results}
    save_json(traces, "traces.json")

# summary table
def get(m, f, B, mode, key):
    return next(r[key] for r in traces["results"]
                if r["model"] == m and r["format"] == f and r["batch"] == B and r["mode"] == mode)

log("    max executor error:", max(c["max_err"] for c in traces["checks"]))
log("    model  fmt     B   act base  act det  act orc   room  w-hit  w-share  bypassed")
models = ["dense"] + [f"{int(round(s * 100))}%" for s in TARGETS]
for m in models:
    for f in (["dense"] if m == "dense" else ["gather", "csr"]):
        for B in BATCHES:
            b, d, o = (get(m, f, B, md, "act") * 100 for md in ["baseline", "detector", "oracle"])
            log(f"    {m:>5}  {f:<6} {B:>3}  {b:7.2f}%  {d:7.2f}%  {o:7.2f}%  {o - b:5.2f}"
                f"  {get(m, f, B, 'baseline', 'weight') * 100:5.1f}%"
                f"  {get(m, f, B, 'baseline', 'weight_share') * 100:6.1f}%"
                f"  {get(m, f, B, 'detector', 'bypassed'):>8,}")

log(f"pipeline finished in {(time.time() - T_START) / 60:.1f} min. Results in {OUT}/")
