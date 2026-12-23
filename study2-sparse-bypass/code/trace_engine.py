"""Cache simulator, detector, bypass cache (from cache_locality_experiments_v3) and the
verified address-extraction engine (from trace_bypass.ipynb). Unchanged code."""
import random, time, math
from collections import deque

# ---- migrated verbatim from cache_locality_experiments_v3.ipynb ----

class CacheSimulator:
    """A cache you can configure: direct-mapped or N-way, LRU or FIFO."""

    def __init__(self, num_lines=256, associativity=4, block_size=64, replacement="LRU"):
        # default = 4-way, so 256/4 = 64 sets of 4 lines each, 64B blocks
        if num_lines % associativity:
            raise ValueError("num_lines must divide evenly by associativity")

        self.num_lines     = num_lines
        self.associativity = associativity
        self.num_sets      = num_lines // associativity
        self.block_size    = block_size
        self.replacement   = replacement

        # Work out the bit positions once, so access() doesn't have to redo it every call.
        self.offset_bits = block_size.bit_length() - 1     # 64 bytes  -> 6 bits  for the offset within a block
        self.index_bits  = self.num_sets.bit_length() - 1  # 64 sets   -> 6 bits  for the index of the set
        self.set_mask    = self.num_sets - 1               # 64 sets   -> 63 = 0b111111   this is to keep low 6 bits = set index

        self.reset()

    def reset(self):
        """Empty the cache and zero the counters."""
        # The _ is a throwaway name: we just want to repeat this num_sets times.
        self.sets  = [dict()  for _ in range(self.num_sets)]  # per set: {tag: address}
        self.order = [deque() for _ in range(self.num_sets)]  # per set: tags, oldest at the front
        self.hits   = 0
        self.misses = 0

    def access(self, address):
        """Look up one address. Returns True on a hit, False on a miss."""
        block = address >> self.offset_bits    # which block this address falls in
        index = block & self.set_mask         # which set that block belongs to
        tag   = block >> self.index_bits      # what identifies the block within the set, left after the index bits are stripped off

        cache_set = self.sets[index]           # {tag: address} for this set
        order     = self.order[index]          # tag order for this set 

        if tag in cache_set:                          # ---- HIT ----
            self.hits += 1
            if self.replacement == "LRU":
                order.remove(tag)                     # pull it out...
                order.append(tag)                     # ...and put it back as newest
            return True

        self.misses += 1                              # ---- MISS ----
        if len(cache_set) >= self.associativity:      # set is full, someone has to go
            del cache_set[order.popleft()]            # front of the queue is the victim
        cache_set[tag] = address                      # install the new block
        order.append(tag)                             # a freshly fetched block is the newest
        return False

    def run_trace(self, addresses):
        """Run a whole list of addresses through the cache and return the stats."""
        for a in addresses:
            self.access(a)
        return self.stats()

    def stats(self):
        total = self.hits + self.misses
        return {
            "hits":      self.hits,
            "misses":    self.misses,
            "total":     total,
            "hit_rate":  self.hits   / total if total else 0.0,
            "miss_rate": self.misses / total if total else 0.0,
        }

    def config(self):
        """One-line description, handy for labelling output."""
        if self.associativity == 1:
            kind = "direct-mapped"
        elif self.associativity == self.num_lines:
            kind = "fully associative"
        else:
            kind = f"{self.associativity}-way"
        return f"{self.num_lines} lines, {kind}, {self.block_size}B blocks, {self.replacement}"




class StreamDetector:
    """Watches one instruction's addresses and decides whether to bypass the cache."""

    SEQ, STRIDE_FAR, RANDOM, UNKNOWN = "SEQ", "STRIDE_FAR", "RANDOM", "UNKNOWN"

    def __init__(self, block_size=64, period=16, reg_thr=0.75,
                 hit_thr=0.10, alpha=0.02, warmup=256):
        self.bs      = block_size
        self.period  = period          # how many accesses between re-decisions
        self.need    = reg_thr * period  # how many must match to call the stream regular
        self.hit_thr = hit_thr         # hit rate below which caching looks pointless
        self.alpha   = alpha           # how fast the hit rate forgets old accesses
        self.warmup  = warmup          # accesses to watch before bypass is allowed

        self.last     = None           # previous address, needed to work out the gap
        self.gap      = None           # the gap currently believed to be the stride
        self.matches  = 0              # how many times that gap repeated this period
        self.seen     = 0              # accesses counted since the last decision
        self.n        = 0              # total accesses on this stream
        self.state    = self.UNKNOWN
        self.hit_ewma = 1.0            # start optimistic: assume useful until proven otherwise

    def observe(self, address):
        """Feed in one address. Every `period` accesses this re-decides the stream's class."""
        if self.last is not None:
            gap = address - self.last

            if gap == self.gap:
                self.matches += 1      # same gap again, more evidence it is regular
            else:
                self.gap = gap         # different gap, this becomes the new candidate

            self.seen += 1

            if self.seen >= self.period:                  # time to make a call
                if self.matches >= self.need:             # the gap held up
                    self.state = self.SEQ if abs(self.gap) < self.bs else self.STRIDE_FAR
                else:                                     # gaps kept changing
                    self.state = self.RANDOM
                self.matches = 0                          # reset for the next period
                self.seen    = 0

        self.last = address
        self.n   += 1
        return self.state

    def feedback(self, hit):
        """Called after the access resolves, once the hit or miss is known."""
        # nudge the running average toward 1 on a hit, toward 0 on a miss
        self.hit_ewma += self.alpha * ((1.0 if hit else 0.0) - self.hit_ewma)

    def should_bypass(self):
        """Bypass only if there is no spatial reuse AND the stream is not hitting."""
        if self.n < self.warmup:                       # too early to judge
            return False
        if self.state in (self.RANDOM, self.STRIDE_FAR):
            return self.hit_ewma < self.hit_thr
        return False                                    # SEQ streams are always worth caching


class DetectorTable:
    """One detector per PC. This is what separates interleaved streams."""

    def __init__(self, **kw):
        self.tab = {}      # {pc: StreamDetector}
        self.kw  = kw      # settings passed on to each new detector

    def get(self, pc):
        """Fetch this PC's detector, creating it the first time this instruction appears."""
        d = self.tab.get(pc)
        if d is None:
            d = StreamDetector(**self.kw)
            self.tab[pc] = d
        return d

    def summary(self):
        """What each stream ended up classified as - useful for checking the mechanism."""
        return {pc: (d.state, round(d.hit_ewma, 3), d.should_bypass())
                for pc, d in self.tab.items()}




class BypassCache(CacheSimulator):
    """Same cache as before, plus a path that skips it entirely."""

    def reset(self):
        super().reset()
        self.bypassed = 0

    def access(self, address, bypass=False):
        if bypass:
            self.bypassed += 1
            self.misses   += 1      # the memory access is still paid for...
            return False            # ...but the cache is left completely untouched
        return super().access(address)




def hot_cold_mix(n=80_000, hot_blocks=200, bs=64, seed=1):
    """PC 0 keeps revisiting a small set of blocks. PC 1 scans straight through and never returns."""
    rng = random.Random(seed)
    out, ptr = [], 0
    for i in range(n):
        if i % 2 == 0:
            out.append((0, rng.randrange(hot_blocks) * bs, "hot"))     # reused
        else:
            out.append((1, (100_000 + ptr) * bs, "cold"))              # streamed once
            ptr += 1
    return out


def sparse_nn_mix(n=80_000, dense_blocks=150, sparse_range=500_000, bs=64, seed=2):
    """PC 0 walks an activation buffer. PC 1 gathers weights from scattered addresses."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append((0, (i // 2 % dense_blocks) * bs, "act"))       # small, reused
        else:
            out.append((1, rng.randrange(sparse_range) * bs, "weight"))  # scattered, never reused
    return out


def run_mixed(trace, mode, table_cls=None, **cfg):
    """
    Run a tagged trace through the cache one of three ways:
      baseline - never bypass, what you get today
      detector - the mechanism decides
      oracle   - cheats, it is told which stream is disposable
    """
    table_cls = table_cls or DetectorTable
    cache = BypassCache(**cfg)
    table = table_cls(block_size=cfg.get("block_size", 64))
    scores = {}                                   # {tag: [hits, total]}

    for pc, address, label in trace:
        bypass, det = False, None

        if mode == "detector":
            det = table.get(pc)                   # this instruction has its own detector
            det.observe(address)
            bypass = det.should_bypass()
        elif mode == "oracle":
            bypass = label in ("cold", "weight")    # perfect knowledge, impossible in reality

        hit = cache.access(address, bypass=bypass)

        if det is not None:
            det.feedback(hit)                     # report the outcome back to the detector

        s = scores.setdefault(label, [0, 0])
        s[1] += 1
        if hit:
            s[0] += 1

    total = cache.hits + cache.misses
    return {
        "overall":  cache.hits / total,
        "per_label":  {t: h / n for t, (h, n) in scores.items()},
        "bypassed": cache.bypassed,
        "table":    table.summary() if mode == "detector" else {},
    }



# ---- address extraction engine ----

import math

# ---------------------------------------------------------------------------
# PCs: one per *instruction* in the forward pass, exactly like the course
# project's DetectorTable expects. Labels are for scoring only:
#   "act"    = activations: x, h, logits (computed and reused within a pass)
#   "param"  = small parameters: biases and the embedding table C
#   "weight" = the weight matrices: values, and CSR indices and row pointers
# The detector never sees labels; only the oracle (bypasses "weight") and scoring use them.
# ---------------------------------------------------------------------------
PC_EMB_READ  = 0   # read a row of C
PC_X_WRITE   = 1   # write the embedded input into the X buffer
PC_BIAS      = 2   # read a bias
PC_X_READ    = 3   # read an input activation inside the matmul
PC_ACC       = 4   # read-modify-write the output accumulator
PC_WEIGHT    = 5   # read a weight value
PC_INDEX     = 6   # read a CSR column index
PC_TANH      = 7   # apply tanh in place on the hidden buffer
PC_ROWPTR    = 8   # read a CSR row pointer (where a row of survivors starts/ends)
ELEM = 4           # float32


class MemoryMap:
    """Hands out non-overlapping, block-aligned base addresses, one per buffer."""
    def __init__(self, align=64):
        self.align, self.next, self.base = align, 0, {}

    def alloc(self, name, n_elems):
        self.base[name] = self.next
        end = self.next + n_elems * ELEM
        self.next = -(-end // self.align) * self.align        # round up to the next block
        return self.base[name]


def build_csr(W, mask):
    """Pack the surviving weights of W (in x out) row by row: values, column indices, row pointers."""
    vals, cols, row_ptr = [], [], [0]
    for i in range(len(W)):
        for j in range(len(W[0])):
            if mask[i][j]:
                vals.append(W[i][j]); cols.append(j)
        row_ptr.append(len(vals))
    return vals, cols, row_ptr


def linear(t, fmt, x, xb, W, mask, bias, bb, accb, O, wmeta):
    """
    One linear layer for a whole batch, in weight-stationary loop order (i -> j -> b):
    each weight is read ONCE, then used for every example in the batch.
    fmt: "dense", "gather" (survivors read at their original dense address), "csr" (survivors packed)
    """
    B, I = len(x), len(x[0])
    acc = [[0.0] * O for _ in range(B)]
    for j in range(O):                                   # accumulator starts at the bias:
        t((PC_BIAS, bb + j * ELEM, "param"))               # each bias read ONCE per batch, like a weight,
        for b in range(B):                               # then used for every example in the batch
            t((PC_ACC, accb + (b * O + j) * ELEM, "act"))
            acc[b][j] = bias[j]

    if fmt == "csr":
        vals, cols, row_ptr, valb, idxb, rpb = wmeta
        t((PC_ROWPTR, rpb, "weight"))                     # start of row 0
        for i in range(I):
            t((PC_ROWPTR, rpb + (i + 1) * ELEM, "weight"))   # where row i ends (its start was read last row)
            for k in range(row_ptr[i], row_ptr[i + 1]):
                t((PC_INDEX, idxb + k * ELEM, "weight")); j = cols[k]
                t((PC_WEIGHT, valb + k * ELEM, "weight")); w = vals[k]
                for b in range(B):
                    t((PC_X_READ, xb + (b * I + i) * ELEM, "act"))
                    t((PC_ACC, accb + (b * O + j) * ELEM, "act"))
                    acc[b][j] += x[b][i] * w
    else:
        wb = wmeta
        for i in range(I):
            row = W[i]
            for j in range(O):
                if fmt == "gather" and not mask[i][j]:
                    continue                             # pruned weight: never touched
                t((PC_WEIGHT, wb + (i * O + j) * ELEM, "weight")); w = row[j]
                for b in range(B):
                    t((PC_X_READ, xb + (b * I + i) * ELEM, "act"))
                    t((PC_ACC, accb + (b * O + j) * ELEM, "act"))
                    acc[b][j] += x[b][i] * w
    return acc


class Executor:
    """Replays the MLP forward pass by hand and logs every memory access as (pc, address, label)."""

    def __init__(self, P, fmt, batch):
        self.P, self.fmt, self.B = P, fmt, batch
        C, W1, W2 = P["C"], P["W1"], P["W2"]
        self.ctx, self.emb = P["block_size"], len(C[0])
        self.I1, self.O1, self.O2 = len(W1), len(W1[0]), len(W2[0])
        m = self.mem = MemoryMap()
        self.Cb   = m.alloc("C",  len(C) * self.emb)
        self.b1b  = m.alloc("b1", self.O1)
        self.b2b  = m.alloc("b2", self.O2)
        self.Xb   = m.alloc("X",  batch * self.I1)       # activation buffers are sized by batch
        self.Hb   = m.alloc("H",  batch * self.O1)
        self.Lb   = m.alloc("L",  batch * self.O2)
        if fmt == "csr":
            v1, c1, r1 = build_csr(W1, P["M1"]); v2, c2, r2 = build_csr(W2, P["M2"])
            self.meta1 = (v1, c1, r1, m.alloc("W1_vals", len(v1)), m.alloc("W1_idx", len(c1)), m.alloc("W1_ptr", len(r1)))
            self.meta2 = (v2, c2, r2, m.alloc("W2_vals", len(v2)), m.alloc("W2_idx", len(c2)), m.alloc("W2_ptr", len(r2)))
        else:
            self.meta1, self.meta2 = m.alloc("W1", self.I1 * self.O1), m.alloc("W2", self.O1 * self.O2)
        # dense format must use every weight, so give it an all-ones mask
        ones = lambda W: [[1] * len(W[0]) for _ in W]
        self.M1 = ones(W1) if fmt == "dense" else P["M1"]
        self.M2 = ones(W2) if fmt == "dense" else P["M2"]

    def forward(self, contexts, trace):
        """contexts: list of B lists of character indices. Appends to trace, returns logits."""
        P, t, B, E = self.P, trace.append, self.B, self.emb
        x = [[0.0] * self.I1 for _ in range(B)]
        for b in range(B):                               # embedding lookup C[X] + flatten (.view)
            for p, ch in enumerate(contexts[b]):
                for k in range(E):
                    t((PC_EMB_READ, self.Cb + (ch * E + k) * ELEM, "param"))
                    t((PC_X_WRITE, self.Xb + (b * self.I1 + p * E + k) * ELEM, "act"))
                    x[b][p * E + k] = P["C"][ch][k]
        W1 = P["W1"] if self.fmt != "csr" else None
        h = linear(t, self.fmt, x, self.Xb, W1, self.M1, P["b1"], self.b1b, self.Hb, self.O1, self.meta1)
        for b in range(B):                               # tanh, in place on H
            for j in range(self.O1):
                t((PC_TANH, self.Hb + (b * self.O1 + j) * ELEM, "act"))
                h[b][j] = math.tanh(h[b][j])
        W2 = P["W2"] if self.fmt != "csr" else None
        return linear(t, self.fmt, h, self.Hb, W2, self.M2, P["b2"], self.b2b, self.Lb, self.O2, self.meta2)


def reference_logits(P, contexts, sparse):
    """Plain (untraced) forward pass: the answer the executor must reproduce."""
    M1 = P["M1"] if sparse else None
    M2 = P["M2"] if sparse else None
    out = []
    for ctx in contexts:
        x = [v for ch in ctx for v in P["C"][ch]]
        h = [math.tanh(P["b1"][j] + sum(x[i] * P["W1"][i][j] * (M1[i][j] if M1 else 1)
                                        for i in range(len(x)))) for j in range(len(P["b1"]))]
        out.append([P["b2"][j] + sum(h[i] * P["W2"][i][j] * (M2[i][j] if M2 else 1)
                                     for i in range(len(h))) for j in range(len(P["b2"]))])
    return out


def make_trace(P, fmt, batch, contexts_batches):
    """Run several consecutive batches through one executor (same buffers, like real inference)."""
    ex, trace, logits = Executor(P, fmt, batch), [], []
    for ctxs in contexts_batches:
        logits.extend(ex.forward(ctxs, trace))
    return trace, logits, ex


