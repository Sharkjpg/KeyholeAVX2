"""Replay a routing trace through this PC's memory tiers: where is each expert when a token needs it?

Exact inference reads every expert the router picks, in full. Experts are all the same
size, so what a token costs is set by where its experts are: VRAM, RAM or the SSD. An
expert in neither VRAM nor RAM costs one SSD read of its full size.

    python lab/tiersim.py MODEL.gguf EVAL.npz [CALIBRATION.npz] [--vram-gb 11.5] [--ram-gb 20] [--shares 0.1,0.5]
    python lab/tiersim.py engine CHATS.npz WIKI.npz [PREDICTED.npz ...]

Traces come from `gptoss.py trace`. Placement and warm-up use the calibration trace, or
the first half of EVAL's sequences when none is given; misses are counted on the rest.
Speeds come from results/rig.json unless given.

`engine` replays the chats through the engine's own tiers and clock instead (see `engine`
below): policies are always chosen on some chats and counted on others.
"""
import argparse
import collections
import heapq
import json
import sys
from pathlib import Path

import numpy as np

from gguf_bytes import header, sizes

ROOT = Path(__file__).resolve().parent.parent


def reads(trace, first=0, last=None):
    """Expert reads in order, [tokens, layers * k] of ids layer * n_expert + expert, for sequences first..last."""
    e = trace["experts"].astype(np.int64)
    ids = (e + (np.arange(len(e)) * int(trace["n_expert"]))[:, None, None]).transpose(1, 0, 2).reshape(e.shape[1], -1)
    ends = np.concatenate([[0], np.cumsum(trace["lengths"])])
    return ids[ends[first] : ends[-1 if last is None else last]]


def hottest(warm, pool):
    """Every expert id, most used in the warm-up reads first."""
    return np.argsort(-np.bincount(warm, minlength=pool), kind="stable")


def static(warm, test, size, pool):
    """Misses of a fixed set: the `size` experts most used in the warm-up reads."""
    return int((~np.isin(test, hottest(warm, pool)[:size])).sum())


def lru(warm, test, size, pool=None):
    """Misses of a least-recently-used cache of `size` experts, already warm from the warm-up reads."""
    cache, misses = collections.OrderedDict(), 0
    for counted, xs in ((0, warm.tolist()), (1, test.tolist())):
        for x in xs:
            if x in cache:
                cache.move_to_end(x)
            else:
                misses += counted
                cache[x] = None
                if len(cache) > size:
                    cache.popitem(last=False)
    return misses


def floor(warm, test, size, pool=None):
    """The fewest misses any cache of `size` experts can have (Belady: evict what is needed
    furthest in the future). It knows the future and its first fill is free, so this is a
    floor, not a policy."""
    test = test.tolist()
    never = len(test)
    nxt, seen = [0] * len(test), {}
    for i in range(len(test) - 1, -1, -1):
        nxt[i] = seen.get(test[i], never)
        seen[test[i]] = i
    cache, heap, misses = {}, [], 0  # cache: id -> its next use; heap may hold stale entries
    for i, x in enumerate(test):
        if x not in cache and len(cache) >= size:
            misses += 1
            if size == 0:
                continue
            while True:
                n, y = heapq.heappop(heap)
                if cache.get(y) == -n:
                    break
            del cache[y]
        cache[x] = nxt[i]
        heapq.heappush(heap, (-nxt[i], x))
    return misses


def promoting(warm, test, cv, cr, uses):
    """VRAM and RAM as two separate LRU caches. The CPU computes an expert that sits in RAM;
    at its `uses`-th use there it moves up to VRAM, and what VRAM gives up moves back to RAM.
    Returns (reads served from VRAM, reads that miss to SSD, moves up), counted over `test`."""
    vram, ram = collections.OrderedDict(), collections.OrderedDict()  # ram: id -> uses since it arrived
    v = s = p = 0
    for counted, xs in ((0, warm.tolist()), (1, test.tolist())):
        for x in xs:
            if x in vram:
                vram.move_to_end(x)
                v += counted
                continue
            s += counted * (x not in ram)
            n = ram.pop(x, 0) + 1
            if n >= uses:
                p += counted
                vram[x] = None
                if len(vram) > cv:
                    ram[vram.popitem(last=False)[0]] = 0
            else:
                ram[x] = n
            if len(ram) > cr:
                ram.popitem(last=False)
    return v, s, p


POLICIES = {"static": static, "LRU": lru, "floor": floor}

# Self-check on a stream small enough to do by hand.
_t, _none = np.array([1, 2, 3, 1, 2, 3]), np.array([], dtype=np.int64)
assert lru(_none, _t, 2) == 6 and floor(_none, _t, 2) == 2 and static(np.array([1, 1, 2]), _t, 2, 4) == 2
assert lru(_none, _t, 3) == 3 and floor(_none, _t, 3) == 0  # LRU pays for its first fill, the floor does not
# 1 2 3 arrive from the SSD into RAM; the second use moves each up to a VRAM of two, so 1 falls back to RAM.
assert promoting(_none, _t, 2, 3, 2) == (0, 3, 3) and promoting(_none, np.tile(_t, 2), 2, 3, 2) == (3, 3, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("eval")
    ap.add_argument("calibration", nargs="?")
    ap.add_argument("--vram-gb", type=float, default=11.5, help="VRAM left for experts on this PC")
    ap.add_argument("--ram-gb", type=float, default=20.0, help="RAM left for experts on this PC")
    ap.add_argument("--vram-rate", type=float, help="GB/s of weights a token can use from VRAM (default: rig.json, naive GEMV)")
    ap.add_argument("--ram-rate", type=float, help="GB/s of weights the CPU can use from RAM (default: rig.json, our MXFP4 kernel)")
    ap.add_argument("--shares", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9", help="cache sizes to try, as shares of the expert pool")
    args = ap.parse_args()

    layers, n_exp, used, expert_bytes, _, fixed = sizes(*header(args.model))
    pool = layers * n_exp
    one = expert_bytes / pool  # bytes of one expert
    ev = np.load(args.eval)
    if args.calibration:
        warm, test, lengths = reads(np.load(args.calibration)), reads(ev), ev["lengths"]
    else:
        half = len(ev["lengths"]) // 2
        warm, test, lengths = reads(ev, 0, half), reads(ev, half), ev["lengths"][half:]
    tokens, per_token = test.shape
    chats = np.split(test, np.cumsum(lengths)[:-1])  # the measured sequences, one by one
    warm, test = warm.ravel(), test.ravel()
    print(f"{Path(args.model).name}: {pool} experts of {one / 1e6:.2f} MB, {per_token} read per token ({per_token * one / 1e9:.3f} GB)")
    print(f"measured on {tokens} tokens of {Path(args.eval).name}, placement and warm-up from "
          f"{len(warm) // per_token} tokens of {Path(args.calibration).name if args.calibration else 'its first half'}")

    w = ev["weights"].astype(np.float32).reshape(-1, used)
    print("routing weight by rank, mean:", " ".join(f"{v:.3f}" for v in w.mean(0)),
          f"  last / first: median {np.median(w[:, -1] / w[:, 0]):.3f}")
    counts = np.bincount(test, minlength=pool)
    order = hottest(warm, pool)
    print("share of expert reads that go to the most-used experts (ranked on these tokens | ranked beforehand, on the warm-up):")
    for share in (0.1, 0.25, 0.5, 0.75):
        n = int(pool * share)
        print(f"  top {share:4.0%} of experts: {np.sort(counts)[::-1][:n].sum() / len(test):.3f} | {counts[order[:n]].sum() / len(test):.3f}   (uniform use: {share:.3f})")

    rig = json.loads((ROOT / "results/rig.json").read_text())
    rate = lambda word: next((b["per_s"] for b in rig["budget"] if word in b["source"]), None)
    vram = args.vram_rate * 1e9 if args.vram_rate else rate("VRAM read")
    # From RAM, what counts is our MXFP4 kernel on the CPU, once rigprobe has measured it.
    ram = args.ram_rate * 1e9 if args.ram_rate else rate("MXFP4") or rate("RAM read")
    ssd = rate("Model file") or rate("sequential")  # expert-sized reads from the real file, once measured

    print(f"\none cache of experts in fast memory (VRAM + RAM); the SSD supplies {ssd / 1e9:.2f} GB/s")
    print(f"{'fast memory':>17}   {'share of expert reads that miss to SSD':^38}   {'SSD-bound tok/s':^25}")
    print(f"{'% of pool':>9} {'GB':>7}   {'uniform':>8} " + " ".join(f"{p:>9}" for p in POLICIES) + "   " + " ".join(f"{p:>7}" for p in POLICIES))
    for share in map(float, args.shares.split(",")):
        size = int(pool * share)
        miss = [policy(warm, test, size, pool) / len(test) for policy in POLICIES.values()]
        speed = [ssd / (m * per_token * one) if m else float("inf") for m in miss]
        print(f"{share:9.0%} {size * one / 1e9:7.1f}   {1 - share:8.3f} " + " ".join(f"{m:9.3f}" for m in miss) + "   " + " ".join(f"{s:7.1f}" for s in speed))

    # This PC, three designs.
    # "CPU": the experts most used in the warm-up live in VRAM for good; RAM caches the rest
    #        and the CPU computes them where they are.
    # "upload": VRAM and RAM are one LRU cache with its hottest part in VRAM; an expert
    #        that is not in VRAM is uploaded when used and computed on the GPU.
    # "promote": the CPU computes what is in RAM, and an expert used there often enough
    #        moves up to VRAM while the one VRAM gives up moves back down.
    cv, cr = int(args.vram_gb * 1e9 / one), int(args.ram_gb * 1e9 / one)
    upload = rate("upload")
    in_vram = np.zeros(pool, bool)
    in_vram[order[:cv]] = True
    rest_warm, rest_test = warm[~in_vram[warm]], test[~in_vram[test]]
    v = 1 - len(rest_test) / len(test)
    # (design, share of reads from VRAM, share from SSD, seconds per byte to use an expert outside VRAM, moves per read)
    rows = [(f"CPU, {name} RAM", v, policy(rest_warm, rest_test, cr, pool) / len(test), 1 / ram, 0) for name, policy in POLICIES.items()]
    rows.append(("upload, LRU", 1 - lru(warm, test, cv) / len(test), lru(warm, test, cv + cr) / len(test), 1 / upload + 1 / vram, 0))
    for uses in (2, 4, 8, 16, 32):
        hv, hs, hp = promoting(warm, test, cv, cr, uses)
        rows.append((f"promote at use {uses}", hv / len(test), hs / len(test), 1 / ram, hp / len(test)))
    # Either way the CPU must learn each layer's routing from the GPU: one hand-off per layer.
    sync = layers * rig.get("gpu", {}).get("handoff_seconds", 0.0)  # the wgpu figure with a small job in front
    print(f"\nthis PC: {args.vram_gb} GB of VRAM holds {cv} experts, {args.ram_gb} GB of RAM {cr}: {(cv + cr) / pool:.1%} of the pool")
    print(f"speeds in GB/s: VRAM {vram / 1e9:.1f}, RAM {ram / 1e9:.1f}, upload {upload / 1e9:.1f}, SSD {ssd / 1e9:.2f}; "
          f"{fixed / 1e9:.3f} GB of fixed weights in VRAM; {layers} GPU-to-CPU hand-offs of {1e6 * sync / layers:.0f} us")
    print(f"{'design':>17}   {'expert reads from':^20}   {'GB per token from':^20}   {'ms per token':^48}   {'tok/s':>6}")
    print(f"{'':>17}   {'VRAM':>6} {'RAM':>6} {'SSD':>6}   {'VRAM':>6} {'RAM':>6} {'SSD':>6}   {'fixed':>6} {'VRAM':>6} {'RAM':>6} {'SSD':>6} {'move':>6} {'sync':>6} {'all':>6}")
    for name, v, s, off_vram, moves in rows:
        gb = [x * per_token * one for x in (v, 1 - v - s, s)]
        # A move is one upload, plus the download of what VRAM gives up (assumed as fast as an upload).
        ms = [1e3 * t for t in (fixed / vram, gb[0] / vram, gb[1] * off_vram, gb[2] * (1 / ssd + off_vram), moves * per_token * one * 2 / upload, sync)]
        print(f"{name:>17}   {v:6.3f} {1 - v - s:6.3f} {s:6.3f}   " + " ".join(f"{g / 1e9:6.3f}" for g in gb)
              + "   " + " ".join(f"{m:6.1f}" for m in ms) + f" {sum(ms):6.1f}   {1e3 / sum(ms):6.2f}")

    # Prompts. Every token of a prompt passes a layer together, so a prompt costs the set of
    # experts it touches. Fast memory (LRU over VRAM + RAM) is as the earlier chats left it.
    cache = collections.OrderedDict()

    def use(xs):
        for x in xs:
            cache.pop(x, None)
            cache[x] = None
            if len(cache) > cv + cr:
                cache.popitem(last=False)

    use(warm.tolist())
    spans = (32, 128, None)
    touched, cold = {n: [] for n in spans}, {n: [] for n in spans}
    for chat in chats:
        for n in spans:
            ids = np.unique(chat[:n]).tolist()
            touched[n].append(len(ids))
            cold[n].append(sum(x not in cache for x in ids))
        use(chat.ravel().tolist())
    print(f"\nprompts: what the first tokens of a chat touch when they pass each layer together, mean of {len(chats)} chats")
    for n in spans:
        t, c = np.mean(touched[n]), np.mean(cold[n])
        label = f"first {n} tokens" if n else f"whole chat, {tokens // len(chats)} tokens"
        print(f"  {label:>24}: {t:5.0f} experts ({t / pool:5.1%} of the pool), {c:5.0f} of them not in fast memory = "
              f"{c * one / 1e9:5.2f} GB, {c * one / ssd:4.1f} s from the SSD")


# The engine's tiers. gpt-oss-120b as `engine chats` runs it: a fixed hot set of 852 experts
# in VRAM (11.3 GB), a cache of 1511 in RAM (20 GB), the rest on the SSD. Costs are the
# engine's own, measured per token on chats 0-2 (results/archive/engine.md), and a token is replayed
# layer by layer on that clock.
ENGINE_VRAM, ENGINE_RAM, LAYERS, K = 852, 1511, 36, 4
LAYER_MS = (21.5 + 1.3 + 1.9) / LAYERS  # attention and hand-off, routing, starting the GPU's experts
ROUTE_MS = 1.3 / LAYERS  # one more router, to predict a later layer
CPU_MS = 31.8 / ((0.703 + 0.074) * 144)  # one expert computed from RAM
OUTPUT_MS = 1.5
READ_MS = {"4.3 GB/s (engine)": 32.5 / (0.074 * 144), "5.58 GB/s (replay)": 13.25e6 / 5.58e9 * 1e3}


class LRU:
    """The engine's RAM: least recently used out. `gone` collects what was evicted."""

    def __init__(self, size):
        self.c, self.size, self.gone = collections.OrderedDict(), size, []

    def __contains__(self, x):
        return x in self.c

    def put(self, x):
        self.c[x] = None
        if len(self.c) > self.size:
            self.gone.append(self.c.popitem(last=False)[0])

    def get(self, ids):
        """Uses these experts (one layer's); returns how many were not there."""
        for x in ids:
            if x in self.c:
                self.c.move_to_end(x)
        miss = [x for x in ids if x not in self.c]
        for x in miss:
            self.put(x)
        return len(miss)


class LRFU(LRU):
    """Evicts the smallest use count that halves every `half` tokens (LFU with ageing)."""

    def __init__(self, size, half):
        self.size, self.h, self.crf, self.last, self.heap, self.now, self.gone = size, half * LAYERS, {}, {}, [], 0, []

    def __contains__(self, x):
        return x in self.crf

    def get(self, ids):
        self.now += 1
        miss = sum(x not in self.crf for x in ids)
        for x in ids:
            self.crf[x] = self.crf.get(x, 0) * 2 ** (-(self.now - self.last.get(x, self.now)) / self.h) + 1
            self.last[x] = self.now
            heapq.heappush(self.heap, (np.log2(self.crf[x]) + self.now / self.h, x, self.now))  # its count, compared at one time
        keep = []
        while len(self.crf) > self.size:
            entry = heapq.heappop(self.heap)
            _, y, at = entry
            if self.last.get(y) != at:
                continue  # stale
            if at == self.now:
                keep.append(entry)  # never evict what this layer uses
                continue
            del self.crf[y], self.last[y]
        for entry in keep:
            heapq.heappush(self.heap, entry)
        return miss


class ARC(LRU):
    """Adaptive replacement cache (Megiddo and Modha): recency list t1, frequency list t2, and ghosts b1, b2."""

    def __init__(self, size):
        self.size, self.p, self.gone = size, 0.0, []
        self.t1, self.t2, self.b1, self.b2 = (collections.OrderedDict() for _ in range(4))

    def __contains__(self, x):
        return x in self.t1 or x in self.t2

    def _replace(self, x):
        if self.t1 and (len(self.t1) > self.p or (x in self.b2 and len(self.t1) == self.p)):
            self.b1[self.t1.popitem(last=False)[0]] = None
        else:
            self.b2[self.t2.popitem(last=False)[0]] = None

    def one(self, x):
        c = self.size
        if x in self.t1:
            del self.t1[x]
            self.t2[x] = None
            return 0
        if x in self.t2:
            self.t2.move_to_end(x)
            return 0
        if x in self.b1 or x in self.b2:
            if x in self.b1:
                self.p = min(c, self.p + max(len(self.b2) / len(self.b1), 1))
                del self.b1[x]
            else:
                self.p = max(0, self.p - max(len(self.b1) / len(self.b2), 1))
                del self.b2[x]
            self._replace(x)
            self.t2[x] = None
            return 1
        if len(self.t1) + len(self.b1) == c:
            if len(self.t1) < c:
                self.b1.popitem(last=False)
                self._replace(x)
            else:
                self.t1.popitem(last=False)
        elif len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2) >= c:
            if len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2) == 2 * c:
                self.b2.popitem(last=False)
            self._replace(x)
        self.t1[x] = None
        return 1

    def get(self, ids):
        return sum(self.one(x) for x in ids)


class TwoQ(ARC):
    """2Q (Johnson and Shasha): new experts wait in a FIFO; only one seen again soon after it left joins the LRU."""

    def __init__(self, size):
        self.size, self.kin, self.kout, self.gone = size, size // 4, size // 2, []
        self.t1, self.b1, self.t2 = collections.OrderedDict(), collections.OrderedDict(), collections.OrderedDict()

    def one(self, x):
        if x in self.t2:
            self.t2.move_to_end(x)
            return 0
        if x in self.t1:
            return 0
        if len(self.t1) + len(self.t2) >= self.size:
            if len(self.t1) > self.kin or not self.t2:
                self.b1[self.t1.popitem(last=False)[0]] = None
                if len(self.b1) > self.kout:
                    self.b1.popitem(last=False)
            else:
                self.t2.popitem(last=False)
        if x in self.b1:
            del self.b1[x]
            self.t2[x] = None
        else:
            self.t1[x] = None
        return 1


def engine_replay(cache, warm, test, in_vram, read_ms, ahead=None, k=0, depth=1, fill="recent"):
    """Replays `test` ([tokens, layers, k] expert ids) on the engine's clock.

    RAM (`cache`) starts as the engine starts it: the experts outside VRAM that `warm` used
    last ("recent"; "often": used most), loaded 16 at a time. A miss is read from the SSD
    and the layer waits. With `ahead` (ahead[t, l, d - 1] = the experts router l + d ranks
    highest on layer l's input, best first), each layer, once its own reads are in, also
    reads the experts among the first `k` predicted for each of the next `depth` layers
    that are in neither VRAM nor RAM. Each such read takes a RAM slot at once; the SSD does
    one read at a time, and a read the token waits for goes before any read ahead that has
    not started. Returns totals: reads from VRAM, RAM and SSD, ms waiting for the SSD and
    in all, reads ahead, reads ahead used, and reads the token waited for."""
    if fill == "recent":
        last = {}
        for t, row in enumerate(warm.reshape(len(warm), -1).tolist()):
            for x in row:
                last[x] = t
        first = [x for x in sorted(last, key=last.get) if not in_vram[x]][-cache.size :]
    else:
        count = np.bincount(warm.ravel(), minlength=len(in_vram))
        count[in_vram] = -1
        first = np.argsort(-count, kind="stable")[: cache.size][::-1].tolist()
    for i in range(0, len(first), 16):
        cache.get(first[i : i + 16])
    cache.gone.clear()
    s = collections.Counter()
    clock = ssd = 0.0  # now; when the SSD finishes what it has started
    queue, waiting, done, fresh = collections.deque(), set(), {}, set()  # reads ahead: not started; their ids; id -> when in; not yet used
    n_expert = len(in_vram) // LAYERS
    for t, token in enumerate(test.tolist()):
        for l, picks in enumerate(token):
            clock += LAYER_MS + (ROUTE_MS * depth if k else 0)
            while queue and max(ssd, queue[0][1]) < clock:  # reads ahead the SSD started before now
                x, at = queue.popleft()
                waiting.discard(x)
                ssd = max(ssd, at) + read_ms
                done[x] = ssd
            ids = [x for x in picks if not in_vram[x]]
            s["vram"] += K - len(ids)
            late = [x for x in ids if x in waiting]  # predicted, but its read has not started: read it now
            for x in late:
                queue.remove(next(q for q in queue if q[0] == x))
                waiting.discard(x)
                fresh.discard(x)
            s["ahead"] -= len(late)
            s["used ahead"] += sum(x in fresh for x in ids)
            fresh.difference_update(ids)
            missed = [x for x in ids if x not in cache]
            s["ssd"] += cache.get(ids) + len(late)
            s["ram"] += len(ids) - len(missed) - len(late)
            until = clock
            for x in missed + late:
                ssd = max(ssd, clock) + read_ms
                until = ssd
            for x in ids:
                if done.get(x, 0) > clock:
                    until = max(until, done[x])
            s["blocked"] += len(missed) + len(late) + sum(done.get(x, 0) > clock for x in ids)
            s["ssd ms"] += until - clock
            clock = until
            for d in range(1, min(depth, LAYERS - 1 - l) + 1) if k else ():
                for e in ahead[t, l, d - 1, :k].tolist():
                    x = (l + d) * n_expert + e
                    if not in_vram[x] and x not in cache:
                        cache.put(x)
                        queue.append((x, clock))
                        waiting.add(x)
                        fresh.add(x)
                        s["ahead"] += 1
            for x in cache.gone:  # evicted: a read ahead not started is dropped
                if x in waiting:
                    waiting.discard(x)
                    queue.remove(next(q for q in queue if q[0] == x))
                    s["ahead"] -= 1
                fresh.discard(x)
                done.pop(x, None)
            cache.gone.clear()
            clock += CPU_MS * len(ids)
        clock += OUTPUT_MS
    s["all ms"] = clock
    return s


def trading(warm, test, pool, vram, ram, most, back, half=32.0, lead=2.0, delay=3):
    """The engine's moves (engine/src/tiers.rs `trades`, model.rs): each layer keeps as many
    experts in VRAM as the `vram` most used in `warm` put there; RAM is an LRU of `ram` of the
    others, first what `warm` used last. After each token, in each layer, the expert computed
    from RAM that has been used most lately (each use counts 1, and half as much every `half`
    tokens) takes the place of the layer's VRAM expert used least lately, if it leads by more
    than `lead`; at most `most` a token, the largest leads first, in place `delay` tokens later.
    The expert that leaves takes the RAM slot of the one that came (`back`, never waiting) or
    leaves memory (exact). Returns (reads from VRAM, reads that miss to the SSD, moves)."""
    n_expert = pool // LAYERS
    in_vram = np.zeros(pool, bool)
    in_vram[hottest(warm.ravel(), pool)[:vram]] = True
    lru = LRU(ram)
    last = {}
    for t, row in enumerate(warm.reshape(len(warm), -1).tolist()):
        for x in row:
            last[x] = t
    for x in [x for x in sorted(last, key=last.get) if not in_vram[x]][-ram:]:
        lru.put(x)
    score, seen = collections.defaultdict(float), collections.defaultdict(int)
    of = lambda x, now: score[x] * 2 ** (-(now - seen[x]) / half)
    v = s = m = 0
    pending = collections.deque()  # (token from which in place, up, down)
    for t, token in enumerate(test.tolist(), 1):
        while pending and pending[0][0] <= t:
            _, up, down = pending.popleft()
            in_vram[up], in_vram[down] = True, False
            lru.c.pop(up, None)  # the engine pins it in RAM until then; here it may have gone
            if back:
                lru.put(down)
        cpu = []
        for picks in token:
            ids = [x for x in picks if not in_vram[x]]
            v += K - len(ids)
            s += lru.get(ids)
            cpu += ids
        for x in (x for picks in token for x in picks):
            score[x], seen[x] = of(x, t) + 1, t
        busy = {x for p in pending for x in p[1:]}
        best, worst = {}, {}
        for x in cpu:
            if x in lru and x not in busy and (x // n_expert not in best or (of(x, t), -x) > best[x // n_expert][0]):
                best[x // n_expert] = ((of(x, t), -x), x)
        for x in np.nonzero(in_vram)[0].tolist():
            if x // n_expert in best and x not in busy and (x // n_expert not in worst or (of(x, t), x) < worst[x // n_expert][0]):
                worst[x // n_expert] = ((of(x, t), x), x)
        leads = sorted(((best[l][0][0] - worst[l][0][0], best[l][1], worst[l][1]) for l in best if l in worst), key=lambda r: (-r[0], r[1]))
        for gap, up, down in leads[:most]:
            if gap > lead:
                pending.append((t + delay, up, down))
                m += 1
    return v, s, m


def routing_ahead(choose, test, n_expert):
    """`ahead` as `engine_replay` takes it, from routing alone (no hidden states): layer l + d's
    experts ranked by how likely each followed the token's layer-l experts in `choose`."""
    a, b = choose % n_expert, test % n_expert
    ahead = np.zeros((len(test), LAYERS, 2, 8), np.int64)
    for d in (1, 2):
        for l in range(LAYERS - d):
            follow = np.full((n_expert, n_expert), 0.01)  # [expert at l, expert at l + d]
            for i in range(K):
                for j in range(K):
                    np.add.at(follow, (a[:, l, i], a[:, l + d, j]), 1)
            score = (follow / follow.sum(1, keepdims=True))[b[:, l]].sum(1)
            ahead[:, l, d - 1] = np.argsort(-score, axis=1, kind="stable")[:, :8]
    return ahead


def engine(argv):
    """The engine's tiers on the recorded chats: hot sets, RAM policies, promotion, reading ahead."""
    ap = argparse.ArgumentParser(prog="tiersim.py engine", description=engine.__doc__)
    ap.add_argument("chats")
    ap.add_argument("wiki")
    ap.add_argument("predicted", nargs="*", help="the engine's router predictions on some chats (npz: first_chat, ahead)")
    args = ap.parse_args(argv)
    tr = np.load(args.chats)
    ids = reads(tr).reshape(-1, LAYERS, K)
    ends = np.concatenate([[0], np.cumsum(tr["lengths"])])
    chats = lambda which: np.concatenate([ids[ends[i] : ends[i + 1]] for i in which])
    wiki = reads(np.load(args.wiki)).reshape(-1, LAYERS, K)
    pool = LAYERS * int(tr["n_expert"])
    hot = lambda warm: np.isin(np.arange(pool), hottest(warm.ravel(), pool)[:ENGINE_VRAM])
    read_ms = READ_MS["4.3 GB/s (engine)"]

    def row(name, s, tokens, extra_ms=0.0):
        n = tokens * LAYERS * K
        cpu, miss = (s["ram"] + s["ssd"]) / tokens, s["ssd"] / tokens
        ms = s["all ms"] / tokens + extra_ms
        print(f"  {name:44} {s['vram'] / n:6.1%} {s['ram'] / n:6.1%} {s['ssd'] / n:6.2%} {miss:6.2f} {CPU_MS * cpu:6.1f} {s['ssd ms'] / tokens:6.1f} {ms:6.1f} {1e3 / ms:6.2f}")

    head = f"  {'':44} {'VRAM':>6} {'RAM':>6} {'SSD':>6} {'miss/t':>6} {'CPU':>6} {'SSD':>6} {'all':>6} {'tok/s':>6}"
    print(f"Engine tiers: {ENGINE_VRAM} experts in VRAM, {ENGINE_RAM} in RAM; per layer {LAYER_MS:.3f} ms + {CPU_MS:.3f} ms per expert from RAM;")
    print(f"an SSD read {read_ms:.2f} ms (4.3 GB/s, as the engine measured) unless a row says otherwise; ms are per token.")

    # 1. Chats 0-2, the engine's number of record: chosen on chats 3-15, or on Wikipedia as today.
    test, choose = chats([0, 1, 2]), chats(range(3, 16))
    print("\n1. Chats 0-2 (the engine's 3 chats). Hot set, RAM's first content and every parameter chosen on chats 3-15 or on Wikipedia.")
    print(head)
    hv, hc = hot(wiki), hot(choose)
    row("hot set and RAM from Wikipedia, LRU (today)", engine_replay(LRU(ENGINE_RAM), wiki, test, hv, read_ms), len(test))
    row("hot set and RAM from chats 3-15, LRU", engine_replay(LRU(ENGINE_RAM), choose, test, hc, read_ms), len(test))
    both = np.concatenate([wiki, choose])
    row("from Wikipedia and chats 3-15, LRU", engine_replay(LRU(ENGINE_RAM), both, test, hot(both), read_ms), len(test))
    row("from chats 3-15, RAM filled by use count", engine_replay(LRU(ENGINE_RAM), choose, test, hc, read_ms, fill="often"), len(test))
    for name, cache in [("ARC", ARC(ENGINE_RAM)), ("2Q", TwoQ(ENGINE_RAM))] + [(f"LRFU, counts halve every {h} tokens", LRFU(ENGINE_RAM, h)) for h in (2, 8, 32, 128)]:
        row(f"from chats 3-15, {name}", engine_replay(cache, choose, test, hc, read_ms), len(test))
    rest = [x for x in test.ravel().tolist() if not hc[x]]
    best = floor(np.array([], dtype=np.int64), np.array(rest), ENGINE_RAM)
    print(f"  best possible RAM cache (knows the future, first fill free), hot set from chats 3-15: {best / test.size:.2%} of reads miss, {best / len(test):.2f} per token")
    for uses in (8, 32, 128):
        v, sm, moves = promoting(choose.ravel(), test.ravel(), ENGINE_VRAM, ENGINE_RAM, uses)
        n = test.size
        move_ms = moves / len(test) * 2 * 13.25e6 / 19.1e9 * 1e3  # an upload, and the move back down assumed as costly
        cpu = (n - v) / len(test)
        ms = 21.5 + 1.3 + 1.9 + OUTPUT_MS + CPU_MS * cpu + read_ms * sm / len(test) + move_ms
        print(f"  promote at use {uses:3} (VRAM an LRU, no fixed set): VRAM {v / n:.1%}, SSD {sm / n:.2%}, {moves / len(test):.2f} moves per token = {move_ms:.1f} ms; all {ms:.1f} ms = {1e3 / ms:.2f} tok/s")

    # 1b. The engine's own moves, exact. The CPU's cost per expert is today's, not the clock
    #     above (commit 81ac561, chats 0-2: 26.7 ms for 77.7% of 144 reads), and a move costs
    #     about 1.1 ms of the CPU's time (measured in the engine: its cost per expert from RAM
    #     rose from 0.229 to 0.244 ms at one move a token). "Read back": the expert that leaves
    #     VRAM is read from the SSD into the RAM slot of the one that came (the engine drops it).
    print("\n1b. Experts trade places between RAM and VRAM as the engine does it (engine/src/tiers.rs); chats 0-2, hot set from Wikipedia, exact.")
    print(f"  {'':44} {'VRAM':>6} {'SSD/t':>6} {'move/t':>6} {'CPU ms':>6}   (SSD/t: reads from the SSD per token, read back included)")
    for vram in (852, 977):
        for most in (0, 1, 2, 4):
            for back in (False, True) if most else (False,):
                v, sm, moves = trading(wiki, test, pool, vram, ENGINE_RAM, most, back)
                ms = 26.7 / (0.777 * 144) * (test.size - v) / len(test) + 1.1 * moves / len(test)
                name = f"{vram} in VRAM, {most} a token" + (", read back" if back else "")
                print(f"  {name:44} {v / test.size:6.1%} {(sm + back * moves) / len(test):6.2f} {moves / len(test):6.2f} {ms:6.1f}")

    # 2. All 16 chats in 4 folds: each fold counted on 4 chats, chosen on the other 12.
    print("\n2. All 16 chats, 4 folds (counted on 4 chats, chosen on the other 12), summed.")
    print(head)
    for name, source in (("hot set and RAM from Wikipedia, LRU", "wiki"), ("hot set and RAM from the other 12 chats, LRU", "chats")):
        total, tokens = collections.Counter(), 0
        for f in range(4):
            fold = chats(range(4 * f, 4 * f + 4))
            warm = wiki if source == "wiki" else chats([i for i in range(16) if i // 4 != f])
            total += engine_replay(LRU(ENGINE_RAM), warm, fold, hot(warm), read_ms)
            tokens += len(fold)
        row(name, total, tokens)

    # 3. Reading ahead from the routing so far alone: needs no hidden states.
    print("\n3. Reading ahead from routing alone: layer l+1's experts ranked by how often they followed layer l's in chats 3-15; chats 0-2.")
    print(f"  {'':44} {'VRAM':>6} {'RAM':>6} {'SSD':>6} {'miss/t':>6} {'CPU':>6} {'SSD':>6} {'all':>6} {'tok/s':>6}   ahead  used  waited")
    guess = routing_ahead(choose, test, pool // LAYERS)
    for k in (0, 1, 2, 4):
        s = engine_replay(LRU(ENGINE_RAM), choose, test, hc, READ_MS["5.58 GB/s (replay)"], guess, k, 1)
        row(f"5.58 GB/s, first {k} of 1 layer ahead", s, len(test))
        print(f"  {'':44} {'':41}   {s['ahead'] / len(test):5.2f} {s['used ahead'] / len(test):5.2f} {s['blocked'] / len(test):6.2f}")

    # 4. Reading ahead with the engine's own router predictions: settings chosen on the
    #    chats of one prediction file, counted on the others.
    if not args.predicted:
        return
    print("\n4. Reading ahead: each layer reads the uncached experts among the first k that routers l+1..l+depth rank highest on its input.")
    runs = []
    for path in args.predicted:
        p = np.load(path)
        first, ahead = int(p["first_chat"]), p["ahead"]
        which = [i for i in range(16) if ends[first] <= ends[i] < ends[first] + len(ahead)]
        chosen = [i for i in range(3, 16) if i not in which]  # never the engine's 3 chats, never the counted ones
        runs.append((which, ahead, chosen))
        got = chats(which)
        for d in (1, 2):
            real = got[:, d:] % 128
            guess = ahead[:, : LAYERS - d, d - 1]
            for n in (4, 8):
                share = (real[..., :, None] == guess[..., None, :n]).any(-1).mean()
                print(f"  chats {which}: router l+{d} on layer l's input has {share:.1%} of layer l+{d}'s picks in its first {n}")
    for which, ahead, chosen in runs:
        got, warm = chats(which), chats(chosen)
        iv = hot(warm)
        print(f"\n  chats {which}, hot set and RAM from chats {chosen}")
        print(f"  {'':44} {'VRAM':>6} {'RAM':>6} {'SSD':>6} {'miss/t':>6} {'CPU':>6} {'SSD':>6} {'all':>6} {'tok/s':>6}   ahead  used  waited")
        for rate, ms in READ_MS.items():
            for k, depth in ((0, 1), (1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2)):
                s = engine_replay(LRU(ENGINE_RAM), warm, got, iv, ms, ahead, k, depth)
                row(f"{rate}, first {k} of {depth} layer(s) ahead" if k else f"{rate}, no reading ahead", s, len(got))
                print(f"  {'':44} {'':41}   {s['ahead'] / len(got):5.2f} {s['used ahead'] / len(got):5.2f} {s['blocked'] / len(got):6.2f}")


# Self-check by hand: two layers of 4 experts, one used per layer, a RAM of 4 that holds
# neither. Without reading ahead both layers wait a whole read; with it, layer 1 waits only
# for what is left of its read once layer 0 has computed and layer 1 has attended.
def _toy():
    global LAYERS, K
    saved = LAYERS, K
    LAYERS, K = 2, 1
    try:
        in_vram = np.zeros(8, bool)
        test = np.array([[[0], [5]]])  # one token: layer 0 uses expert 0, layer 1 uses expert 1 (id 5)
        ahead = np.zeros((1, 2, 1, 1), np.int64)
        ahead[0, 0, 0, 0] = 1  # layer 0's input predicts expert 1 of layer 1
        cold = engine_replay(LRU(4), np.array([[[2], [6]]]), test, in_vram, 10.0)
        warm = engine_replay(LRU(4), np.array([[[2], [6]]]), test, in_vram, 10.0, ahead, 1, 1)
        assert cold["ssd"] == 2 and cold["ssd ms"] == 20.0 and warm["ahead"] == 1 and warm["used ahead"] == 1
        # The read ahead starts when layer 0's own read is in and runs while layer 0 computes and layer 1 attends.
        assert abs(warm["ssd ms"] - (10.0 + 10.0 - CPU_MS - LAYER_MS - ROUTE_MS)) < 1e-9
        # Expert 0 starts in VRAM; 1 is used every token: read once, it leads by more than 2 after
        # its third use, and from the sixth token on the GPU computes it.
        assert trading(np.array([[[0]]]), np.array([[[1]]] * 8), 4, 1, 2, 1, True) == (3, 1, 1)
    finally:
        LAYERS, K = saved


_toy()

if __name__ == "__main__":
    if sys.argv[1:2] == ["engine"]:
        engine(sys.argv[2:])
    else:
        main()
