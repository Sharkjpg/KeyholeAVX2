"""The engine's tiers and clock without the model: what would a change of policy do to the speed?

`engine chats ... --record RUN.bin` writes, per token, the experts each layer's router
picked, how each router ranks all its experts, what the engine read ahead, and what the
token cost. This replays such a run: it follows where every expert is (VRAM, RAM, the
SSD) by the engine's own rules, copied here from model.rs, store.rs and tiers.rs, and
puts a clock on it. A run takes a second, needs no rig, and several can run at once.

    python lab/sim.py RUN.bin WARM.bin                      # the run as it was, against what the engine counted and timed
    python lab/sim.py RUN.bin WARM.bin --no-wait 0 --wanted 2 --ram-gb 16 ...   # the same tokens under other settings
    python lab/sim.py fit RUN.bin WARM.bin [RUN.bin WARM.bin ...]               # the clock's constants, from recorded runs

To try a rule the engine does not have, change it here as you would there (`Engine.held`
is what a router may pick; `Store` is RAM; `trades` the moves), and compare with the
recorded run under the rule it has. Keep this file the engine's copy: a change to a tier
rule in the engine goes in here in the same branch, and a fresh recording replayed with
no options must then say "the same at N of N tokens" on every count.

What it can and cannot tell (results/archive/sim.md has the measured accuracy):
- Exact mode: the picks follow from the tokens, so where experts are, and every count the
  engine prints, come out as in the engine. The times are a model with fitted constants.
- Never waiting: the picks depend on what is held. From a recording of the same mode and
  settings the simulated picks are the engine's; under other settings they are a first
  guess, because a substituted expert changes what later routers want, and the recording
  cannot show that.
- Not the read path's mechanics below a few percent (the order of reads, reader threads),
  and not costs beyond the range its recordings cover (more than two moves a token).
- Nothing about the quality of answers, the speed of a kernel, or correctness: those need
  the model and the rig.
"""
import argparse
import collections
import sys

import numpy as np

NONE = -1
PAGE = 4096
# model.rs
MOVES = 2
# tiers.rs
HALF, LEAD = 32.0, 2.0
# store.rs
READERS = 8

# The clock, in ms unless said otherwise; this PC only. `python lab/sim.py fit` prints this
# line from recorded runs (results/archive/sim.md says which, and how far off it then is).
#   gpu_layer[n], cpu_layer[n]: a layer of which the CPU computes n experts. The GPU side is
#       attention, routing, the hand-off and the layer's share of the output; with n = 0
#       nothing hides the GPU's own experts. The CPU's part is its experts and the hand-off.
#   cpu_guess: more per layer when the CPU reads ahead (it guesses the next layer's experts).
#   gpu_mask: more per layer never waiting (the routers' masks go to the GPU).
#   gpu_out: of the GPU side, the part after the last layer (final norm, output matrix,
#       reading the logits back): not fitted, it only places that time at the token's end.
#   gpu_pos: more per position of context. gpu_move: per expert the GPU copies into VRAM
#       during the token. cpu_move: per expert packed for VRAM during the token.
#   other, other_move: per token outside the engine's three columns, and per expert packed.
#   emb: exact, the embedding row's read at the start of a token (not fitted: tokens that
#       wait for no expert show 0.24 to 0.34 ms in the engine's SSD column).
#   ssd_one, ssd_all, ssd_nw: GB/s of one read alone, and of all reads together, exact and
#       never waiting. results/rig.json measured 2.98 and 5.51 on an idle PC. The last two
#       are fitted, and they are the day's: 4.35 and 4.0 on 2026-11-25, with the engine's
#       exact speed 8% below the day before's. Why never waiting gets less is not established.
COSTS = dict(gpu_layer=[0.3362, 0.1598, 0.1267, 0.1377, 0.1544], cpu_layer=[0.0, 0.2646, 0.5076, 0.7444, 0.9385], cpu_guess=0.034965, gpu_mask=0.011767, gpu_out=1.3, gpu_pos=6.3e-05, gpu_move=0.188497, cpu_move=0.081729, other=0.012817, other_move=0.01885, emb=0.3, ssd_one=2.98, ssd_all=4.35, ssd_nw=4.0)


def read_run(path):
    """A recording (`engine chats --record`, cli/gptoss.rs `chats`): its settings and its tokens."""
    raw = np.fromfile(path, np.uint8)
    names = "layers experts used n in_vram slots ahead wanted mode".split()
    head = dict(zip(names, map(int, raw[:36].view("<u4"))))
    token = np.dtype([
        ("pos", "<u4"), ("top", "<u4"), ("step", "<f4"), ("gpu", "<f4"), ("ssd", "<f4"), ("cpu", "<f4"),
        ("vram", "<u2"), ("ram", "<u2"), ("from_ssd", "<u2"), ("substitutes", "<u2"), ("late", "<u2"), ("moves", "<u2"),
        ("picks", "u1", (head["layers"], head["used"])), ("guess", "u1", (head["layers"], head["used"])),
        ("rank", "u1", (head["layers"], head["experts"])),
    ])
    assert (len(raw) - 36) % token.itemsize == 0, f"{path} is not a recording of this format"
    head["no_wait"], head["still"] = bool(head["mode"] & 1), bool(head["mode"] & 2)
    return head, raw[36:].view(token)


def read_warm(path):
    """A warm-up trace (tiers.rs `Trace`): layers, experts per layer, and every expert used, in order."""
    raw = np.fromfile(path, np.uint8)
    layers, tokens, used, experts = map(int, raw[:16].view("<u4"))
    picks = raw[16:].reshape(tokens, layers, used).astype(np.int64)
    return layers, experts, (picks + (np.arange(layers) * experts)[None, :, None]).ravel()


def sizes(n):
    """Bytes of one expert matrix, of the RAM set aside for it, and of an expert in VRAM (store.rs)."""
    matrix = n * (n // 32 * 17)
    return matrix, (matrix + PAGE - 1 + PAGE - 1) // PAGE * PAGE, 3 * (matrix + n * 4)


def plan(warm, vram):
    """tiers.rs `plan`: which experts start in VRAM (the `vram` the warm-up used most, of equals
    the lower number), and the others it used, least recently used first."""
    layers, experts, ids = warm
    pool = layers * experts
    count = np.bincount(ids, minlength=pool)
    last = np.zeros(pool, np.int64)
    used, back = np.unique(ids[::-1], return_index=True)
    last[used] = len(ids) - back
    in_vram = np.zeros(pool, bool)
    in_vram[np.argsort(-count, kind="stable")[:vram]] = True
    rest = np.flatnonzero(~in_vram & (last > 0))
    return in_vram, rest[np.argsort(last[rest], kind="stable")]


class Disk:
    """The clock, and the SSD on it. Reads (one per matrix, three per expert) wait in one
    line for READERS threads, as in store.rs. A read alone runs at `one` bytes per ms;
    together they share `total`."""

    def __init__(self, slots, matrix, one, total, readers=READERS, first=False):
        self.t = 0.0
        self.matrix, self.one, self.total, self.readers, self.first = float(matrix), one, total, readers, first
        self.queue = collections.deque()  # slots whose reads no thread has taken yet
        self.active = []                  # [bytes left, slot]
        self.pending = [0] * slots        # slot -> its reads not yet finished
        self.loading = True               # the engine's start is not timed: reads take no time

    def start(self, slot):
        if not self.loading:
            self.pending[slot] = 3
            self.queue.extend([slot] * 3)

    def _next(self, limit):
        """Runs the SSD to its next finished read, or to time `limit` if that comes first.
        Returns whether a read finished."""
        while self.queue and len(self.active) < self.readers:
            self.active.append([self.matrix, self.queue.popleft()])
        if not self.active:
            return False
        rate = min(self.one, self.total / len(self.active))
        left = min(r[0] for r in self.active)
        if self.t + left / rate > limit:
            for r in self.active:
                r[0] -= (limit - self.t) * rate
            self.t = limit
            return False
        self.t += left / rate
        still = []
        for r in self.active:
            r[0] -= left
            if r[0] > 1e-3:
                still.append(r)
            else:
                self.pending[r[1]] -= 1
        self.active = still
        return True

    def advance(self, ms):
        limit = self.t + ms
        while self._next(limit):
            pass
        self.t = limit

    def wait(self, slots):
        """Until none of `slots` has a read on its way. With `first`, their reads that no
        thread has taken go to the front of the line."""
        slots = [s for s in slots if self.pending[s]]
        if not slots:
            return
        if self.first:
            self.queue = collections.deque(sorted(self.queue, key=lambda s: s not in slots))
        while any(self.pending[s] for s in slots):
            assert self._next(float("inf")), "a read is awaited that was never started"


class Store:
    """store.rs: which expert each RAM slot holds. The least recently used makes room."""

    def __init__(self, pool, slots, disk):
        self.disk = disk
        self.slot_of = [NONE] * pool
        self.owner = [NONE] * slots
        self.used = np.zeros(slots, np.int64)
        self.pinned = np.zeros(slots, bool)
        self.ahead = [False] * slots
        self.now = 0
        self.late = 0
        self.read_ahead = [0, 0]

    def fill(self, id, ahead):
        slot = int(np.where(self.pinned, np.iinfo(np.int64).max, self.used).argmin())  # of equals, the first
        self.empty(slot)
        self.used[slot], self.ahead[slot] = self.now, ahead
        self.owner[slot], self.slot_of[id] = id, slot
        self.disk.start(slot)

    def empty(self, slot):
        self.disk.wait([slot])
        if self.owner[slot] != NONE:
            self.slot_of[self.owner[slot]] = NONE
            self.owner[slot] = NONE

    def get(self, ids):
        self.now += 1
        for id in ids:
            slot = self.slot_of[id]
            if slot != NONE:
                self.used[slot] = self.now
                self.read_ahead[1] += self.ahead[slot]
                self.ahead[slot] = False
                self.late += self.disk.pending[slot] > 0
        missing = [id for id in ids if self.slot_of[id] == NONE]
        for id in missing:
            self.fill(id, False)
        self.disk.wait([self.slot_of[id] for id in ids])
        return len(missing)

    def prefetch(self, ids):
        for id in ids:
            if self.slot_of[id] == NONE:
                self.fill(id, True)
                self.read_ahead[0] += 1

    def holds(self, id):
        return self.slot_of[id] != NONE

    def pin(self, id):
        self.disk.wait([self.slot_of[id]])
        self.pinned[self.slot_of[id]] = True

    def give(self, id):
        slot = self.slot_of[id]
        self.pinned[slot], self.ahead[slot], self.slot_of[id], self.owner[slot], self.used[slot] = False, False, NONE, NONE, 0


class Recent:
    """tiers.rs `Recent`: each use counts 1 and half as much every `half` tokens after, in f32 as there."""

    def __init__(self, pool, half=HALF):
        self.score, self.seen, self.now, self.half = np.zeros(pool, np.float32), np.zeros(pool, np.int64), 0, np.float32(half)

    def of(self, ids=slice(None)):
        return self.score[ids] * np.exp2(-(self.now - self.seen[ids]).astype(np.float32) / self.half)

    def token(self, used):
        self.now += 1
        ids, count = np.unique(np.asarray(used, np.int64), return_counts=True)
        self.score[ids] = self.of(ids) + count.astype(np.float32)
        self.seen[ids] = self.now


def trades(recent, up, in_vram, experts, most, lead=LEAD):
    """tiers.rs `trades`: per layer, the expert of `up` used most lately against the one of
    `in_vram` (a mask) used least lately, if it leads by more than `lead`; the largest
    leads first, at most `most`. Of equals the lower number. Returns (up, down) pairs."""
    of, best = recent.of(), {}
    for id in up:
        layer, score = id // experts, of[id]
        if layer not in best or score > best[layer][0] or (score == best[layer][0] and id < best[layer][1]):
            best[layer] = (score, id)
    found = []
    for layer, (score, id) in best.items():
        down = layer * experts + np.flatnonzero(in_vram[layer * experts : (layer + 1) * experts])
        if len(down):
            least = int(down[np.argmin(of[down])])
            if score - of[least] > np.float32(lead):
                found.append((float(score - of[least]), id, least))
    found.sort(key=lambda r: (-r[0], r[1]))
    return [(up, down) for _, up, down in found[:most]]


class Engine:
    """model.rs: one token at a time through the tiers. `run` is a recording's tokens; the
    settings default to the recording's own."""

    def __init__(self, head, run, warm, vram=None, slots=None, no_wait=None, ahead=None, wanted=None, still=None,
                 moves=MOVES, half=HALF, lead=LEAD, readers=READERS, first=False, costs=COSTS):
        self.head, self.run, self.c = head, run, costs
        self.layers, self.experts = head["layers"], head["experts"]
        pool = self.layers * self.experts
        self.no_wait = head["no_wait"] if no_wait is None else no_wait
        self.ahead = head["ahead"] if ahead is None else ahead
        self.wanted = head["wanted"] if wanted is None else wanted
        self.still = head["still"] if still is None else still
        self.moves, self.lead = moves, lead
        slots = head["slots"] if slots is None else slots
        matrix = sizes(head["n"])[0]
        self.disk = Disk(slots, matrix, costs["ssd_one"] * 1e6, costs["ssd_nw" if self.no_wait else "ssd_all"] * 1e6, readers, first)
        self.store = Store(pool, slots, self.disk)
        # Model::open: the hot set goes to VRAM through RAM, one expert at a time; then RAM
        # gets what a cache would hold after the warm-up, 16 at a time.
        in_vram, recent = plan(warm, head["in_vram"] if vram is None else vram)
        self.vram = in_vram.tolist()  # [expert]: whether VRAM holds it (model.rs `slot`)
        self.whole = in_vram.reshape(self.layers, self.experts).all(1).tolist()  # [layer]: all its experts are in VRAM, so it has no hand-off
        for id in np.flatnonzero(in_vram).tolist():
            self.store.get([id])
        recent = recent[max(0, len(recent) - slots):].tolist()
        for i in range(0, len(recent), 16):
            self.store.get(recent[i : i + 16])
        self.disk.loading = False
        self.recent = Recent(pool, half)
        self.wants = [0] * pool
        self.routed, self.packing, self.next = [], [], []
        # Per token: the engine's columns and counts, and what the clock's constants multiply.
        self.out = collections.defaultdict(list)

    def held(self, id):
        """Never waiting, whether a router may pick this expert (model.rs `mask_to_gpu`): VRAM or RAM holds it."""
        return self.vram[id] or self.store.slot_of[id] != NONE

    def trade(self):
        """model.rs `trade`: which experts start moving into VRAM, from the tokens before."""
        busy = {id for move in self.next for id in move}
        up = [id for id in self.routed if not self.vram[id] and self.store.holds(id) and id not in busy]
        if self.still or not up or self.moves == 0:
            return
        down = np.array(self.vram)
        down[list(busy)] = False
        for rising, leaving in trades(self.recent, up, down, self.experts, self.moves, self.lead):
            self.store.pin(rising)
            self.packing.append((rising, leaving))

    def token(self, i):
        c, disk, store, vram = self.c, self.disk, self.store, self.vram
        layers, experts = self.layers, self.experts
        row = self.run[i]
        picked, guessed, ranked = row["picks"].tolist(), row["guess"].tolist(), row["rank"].tolist()
        start = disk.t
        self.trade()
        packing, copying = len(self.packing), len(self.next)
        gpu = ssd = cpu = 0.0
        if not self.no_wait:
            disk.advance(c["emb"])
            ssd += c["emb"]
        # What every layer costs the GPU side and the CPU's part whatever the CPU computes of it.
        gpu_every = (c["gpu_pos"] * int(row["pos"]) + c["gpu_move"] * copying) / layers + c["gpu_mask"] * self.no_wait
        cpu_every = c["cpu_move"] * packing / layers
        # The GPU side is timed from the end of one CPU's part to the start of the next, so it
        # depends on the layer before: gpu_layer[its n], which holds a share of the output's
        # time; that share is taken out here and the output added whole at the token's end.
        after = lambda n: c["gpu_layer"][n] - c["gpu_out"] / layers
        routed, counts, by, before = [], collections.Counter(), [0] * 5, None  # by[n]: layers of which the CPU computed n experts
        for l in range(layers):
            g = gpu_every + (after(before) if before is not None else 0.0)
            disk.advance(g)
            gpu += g
            base = l * experts
            if self.no_wait:
                # kernels PICK: the best four among the experts VRAM or RAM hold; should fewer be held, the best of the others.
                picks = []
                for e in ranked[l]:
                    if self.held(base + e):
                        picks.append(base + e)
                        if len(picks) == 4:
                            break
                else:
                    picks += [base + e for e in ranked[l] if base + e not in picks][: 4 - len(picks)]
                wanted = [base + e for e in ranked[l][:4]]
            elif self.head["no_wait"]:
                picks = wanted = [base + e for e in ranked[l][:4]]  # a recording that never waited: what its routers wanted
            else:
                picks = wanted = [base + e for e in picked[l]]
            counts["substitutes"] += sum(id not in picks for id in wanted)
            routed += picks
            if self.whole[l]:  # the GPU goes on alone (its time without a hand-off is not modelled: the clock is for gpt-oss-120b)
                counts["vram"] += 4
                continue
            # model.rs `cpu_part`.
            ids = [id for id in picks if not vram[id]]
            (late, at) = (store.late, disk.t)
            fetched = store.get(ids)
            ssd += disk.t - at
            ahead = [(l + 1) * experts + e for e in guessed[l][: self.ahead]] if l + 1 < layers else []
            ahead = [id for id in ahead if not vram[id]]
            if self.no_wait:
                for id in wanted:
                    if not vram[id] and store.slot_of[id] == NONE:
                        self.wants[id] += 1
                        if self.wants[id] == self.wanted:
                            self.wants[id] = 0
                            ahead.append(id)
            at = disk.t
            store.prefetch(ahead)
            disk.advance(c["cpu_layer"][len(ids)] + cpu_every + c["cpu_guess"] * (self.ahead > 0 and l + 1 < layers))
            cpu += disk.t - at
            before = len(ids)
            by[before] += 1
            counts["vram"] += 4 - len(ids)
            counts["from_ssd"] += fetched
            counts["ram"] += len(ids) - fetched
            counts["late"] += store.late - late
        g = c["gpu_out"] + (after(before) if before is not None else 0.0)
        disk.advance(g + c["other"] + c["other_move"] * packing)
        gpu += g
        # The end of model.rs `step`: what the GPU copied this token is in VRAM.
        for up, down in self.next:
            vram[up], vram[down] = True, False
            store.give(up)
        counts["moves"] = len(self.next)
        self.next, self.packing = self.packing, []
        self.recent.token(routed)
        self.routed = routed
        for name, value in dict(counts, gpu=gpu, ssd=ssd, cpu=cpu, step=disk.t - start, by=by,
                                packing=packing, copying=copying, pos=int(row["pos"]), same_picks=routed == (row["picks"].astype(np.int64) + np.arange(layers)[:, None] * experts).ravel().tolist()).items():
            self.out[name].append(value)

    def all(self, tokens=None):
        for i in range(len(self.run) if tokens is None else tokens):
            self.token(i)
        return {name: np.array(values) for name, values in self.out.items()}


COUNTS = ["vram", "ram", "from_ssd", "substitutes", "late", "moves"]


def report(what, s, engine=None):
    """As cli/gptoss.rs `report` prints a run; with `engine` (the recording's tokens), the engine's own figures beside it."""
    tokens = len(s["gpu"])
    reads = max(1, int(s["vram"].sum() + s["ram"].sum() + s["from_ssd"].sum()))
    seconds = s["step"].sum() / 1e3
    ms = lambda v: v.sum() / tokens
    print(f"{what}: {tokens} tokens in {seconds:.1f} s = {tokens / seconds:.2f} tok/s" + (f"      engine: {tokens / engine['step'].sum():.2f}" if engine is not None else ""))
    line = lambda sim, real: sim + (f"      engine: {real}" if engine is not None else "")
    share = lambda v, name: f"{100 * v[name].sum() / reads:.1f}%"
    print(line(f"  expert reads: VRAM {share(s, 'vram')}, RAM {share(s, 'ram')}, SSD {share(s, 'from_ssd')}",
               engine is not None and f"{share(engine, 'vram')}, {share(engine, 'ram')}, {share(engine, 'from_ssd')}"))
    print(line(f"  ms per token: GPU and hand-offs {ms(s['gpu']):.1f}, SSD {ms(s['ssd']):.1f}, CPU experts {ms(s['cpu']):.1f}",
               engine is not None and f"{1e3 * ms(engine['gpu']):.1f}, {1e3 * ms(engine['ssd']):.1f}, {1e3 * ms(engine['cpu']):.1f}"))
    per = lambda v, name: f"{v[name].sum() / tokens:.2f}"
    print(line(f"  per token: {per(s, 'substitutes')} substitutes ({share(s, 'substitutes')} of picks), {per(s, 'late')} waited for on their way from the SSD, {per(s, 'moves')} moved into VRAM",
               engine is not None and f"{per(engine, 'substitutes')}, {per(engine, 'late')}, {per(engine, 'moves')}"))


def check(s, run):
    """How close the replay of a run as it was recorded comes to the engine, token by token."""
    tokens = len(run)
    print("\nagainst the engine, token by token:")
    for name in COUNTS:
        same = int((s[name] == run[name]).sum())
        print(f"  {name:>12}: the same at {same} of {tokens} tokens; in all {int(s[name].sum())} against {int(run[name].sum())}")
    print(f"  {'picks':>12}: the same at {int(s['same_picks'].sum())} of {tokens} tokens")
    for name in ("gpu", "ssd", "cpu", "step"):
        sim, real = s[name], 1e3 * run[name].astype(np.float64)
        r = np.corrcoef(sim, real)[0, 1] if sim.std() > 0 and real.std() > 0 else float("nan")
        print(f"  {name:>12}: {sim.mean():6.2f} ms per token against {real.mean():6.2f} ({100 * (sim.mean() / real.mean() - 1):+5.1f}%), correlation over tokens {r:.2f}")


def chats_of(run):
    """Where each chat of a recording starts and ends."""
    starts = np.flatnonzero(run["pos"] == 0).tolist() + [len(run)]
    return list(zip(starts[:-1], starts[1:]))


def fit(pairs):
    """The clock's constants from recordings. Each run is replayed as it was (what the replay
    counts does not depend on the clock) and the engine's GPU and CPU columns are regressed on
    those counts. Then the SSD's speed, exact and never waiting, is set so that the replays
    of each kind wait for it as long, in all, as the engine did."""
    runs = [(read_run(run), read_warm(warm)) for run, warm in pairs]
    rows = collections.defaultdict(list)
    for (run_path, _), ((head, run), warm) in zip(pairs, runs):
        s = Engine(head, run, warm).all()
        for name in COUNTS:
            if (s[name] != run[name]).any() and name != "late":
                print(f"warning: {run_path}: {name} differs from the engine at {int((s[name] != run[name]).sum())} tokens")
        ones = np.ones(len(run))
        rows["gpu"].append((np.column_stack([s["by"], s["pos"], s["copying"], ones * head["layers"] * head["no_wait"]]), 1e3 * run["gpu"]))
        rows["cpu"].append((np.column_stack([s["by"], s["packing"], ones * (head["layers"] - 1) * (head["ahead"] > 0)]), 1e3 * run["cpu"]))
        rows["other"].append((np.column_stack([ones, s["packing"]]), 1e3 * (run["step"] - run["gpu"] - run["ssd"] - run["cpu"])))
    names = dict(gpu=[("gpu_layer", n) for n in range(5)] + ["gpu_pos", "gpu_move", "gpu_mask"], cpu=[("cpu_layer", n) for n in range(5)] + ["cpu_move", "cpu_guess"], other=["other", "other_move"])
    costs = {k: list(v) if isinstance(v, list) else v for k, v in COSTS.items()}
    for column, parts in rows.items():
        x, y = np.concatenate([p[0] for p in parts]).astype(np.float64), np.concatenate([p[1] for p in parts]).astype(np.float64)
        keep = y < np.percentile(y, 99.5)  # a token the system interrupted says nothing about the engine
        x, y = x[keep], y[keep]
        # What is the same in every token of these runs (no moves at all; one mode only) cannot
        # be told from the rest: it stays as it is, and its part is taken off first.
        used = x.min(0) != x.max(0)
        used[0] |= column == "other"  # the constant itself
        value = lambda name: costs[name[0]][name[1]] if isinstance(name, tuple) else costs[name]
        y = y - sum(x[:, j] * value(name) for j, name in enumerate(names[column]) if not used[j])
        found, *_ = np.linalg.lstsq(x[:, used], y, rcond=None)
        error = x[:, used] @ found - y
        for name, value in zip([n for n, u in zip(names[column], used) if u], found):
            if isinstance(name, tuple):
                costs[name[0]][name[1]] = round(float(value), 4)
            else:
                costs[name] = round(float(value), 6)
        print(f"{column}: the fit is off by {error.std():.2f} ms on a token")
    for name, mode in (("ssd_all", False), ("ssd_nw", True)):
        some = [((head, run), warm) for (head, run), warm in runs if head["no_wait"] == mode]
        real = sum(1e3 * float(run["ssd"].sum()) for (_, run), _ in some)
        low, high = 1.0, 12.0
        for _ in range(10 if some else 0):
            costs[name] = round((low + high) / 2, 2)
            waited = sum(Engine(head, run, warm, costs=costs).all()["ssd"].sum() for (head, run), warm in some)
            low, high = (costs[name], high) if waited > real else (low, costs[name])
    print("COSTS = dict(" + ", ".join(f"{k}={v}" for k, v in costs.items()) + ")")


def main(argv):
    if argv[:1] == ["fit"]:
        return fit(list(zip(argv[1::2], argv[2::2])))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="a recording: engine chats ... --record RUN.bin")
    ap.add_argument("warm", help="the warm-up trace the engine starts from")
    ap.add_argument("--chats", type=int, help="only the recording's first chats")
    ap.add_argument("--exact", action="store_true", help="exact, whatever the recording was")
    ap.add_argument("--no-wait", type=int, metavar="K", help="never waiting, K predicted experts admitted per layer")
    ap.add_argument("--wanted", type=int, metavar="W", help="never waiting: a wanted expert is admitted the W-th time (0: never; 1 with --no-wait unless given)")
    ap.add_argument("--still", action="store_true", help="no expert moves into VRAM")
    ap.add_argument("--moves", type=int, default=MOVES, help="most experts moved into VRAM per token")
    ap.add_argument("--lead", type=float, default=LEAD, help="uses an expert in RAM must lead by to move up")
    ap.add_argument("--half", type=float, default=HALF, help="tokens in which a use fades to half")
    ap.add_argument("--vram", type=int, help="experts in VRAM at the start")
    ap.add_argument("--vram-gb", type=float)
    ap.add_argument("--ram-gb", type=float)
    ap.add_argument("--smaller", type=float, default=1.0, metavar="F", help="experts in RAM and on the SSD are F times their size: RAM holds 1/F as many, a read is F times the bytes (--vram for VRAM)")
    ap.add_argument("--readers", type=int, default=READERS, help="reads the SSD is given at once")
    ap.add_argument("--first", action="store_true", help="a read the token waits for goes to the front of the line")
    args = ap.parse_args(argv)

    head, run = read_run(args.run)
    warm = read_warm(args.warm)
    _, region, one = sizes(head["n"])
    if args.chats:
        run = run[: chats_of(run)[args.chats - 1][1]]
    no_wait = True if args.no_wait is not None else False if args.exact else head["no_wait"]
    ahead = args.no_wait if args.no_wait is not None else head["used"] if args.exact else head["ahead"]
    still = args.still or (head["still"] and not (args.exact or args.no_wait is not None))
    wanted = args.wanted if args.wanted is not None else 1 if args.no_wait is not None else head["wanted"]
    slots = int((head["slots"] if args.ram_gb is None else int(args.ram_gb * 1e9) // (3 * region)) / args.smaller)
    costs = dict(COSTS, **{k: COSTS[k] / args.smaller for k in ("ssd_one", "ssd_all", "ssd_nw")})
    # As cli/gptoss.rs `open`: never waiting or still, 11.3 GB of experts unless told otherwise.
    vram = args.vram if args.vram is not None else int(args.vram_gb * 1e9 / one) if args.vram_gb is not None else None
    if vram is None and (no_wait, still) != (head["no_wait"], head["still"]):
        vram = int(11.3e9 / one) if no_wait or still else head["in_vram"]
    vram = head["in_vram"] if vram is None else vram
    as_recorded = (no_wait, ahead, still, slots, vram) == (head["no_wait"], head["ahead"], head["still"], head["slots"], head["in_vram"]) and \
        (not no_wait or wanted == head["wanted"]) and (args.moves, args.lead, args.half, args.readers, args.first, args.smaller) == (MOVES, LEAD, HALF, READERS, False, 1.0)
    mode = f"never waiting, {ahead} admitted ahead, a wanted one at want {wanted}" if no_wait else "exact"
    print(f"{mode}; {vram} experts in VRAM, room for {slots} in RAM" + ("; still" if still else f"; at most {args.moves} moves a token"))
    if no_wait != head["no_wait"]:
        print("  the recording is of the other mode: these picks are a first guess (they ignore what a substitute changes later)")
    elif no_wait and not as_recorded:
        print("  other settings than the recording's: these picks are a first guess (they ignore what a substitute changes later)")
    s = Engine(head, run, warm, vram, slots, no_wait, ahead, wanted, still, args.moves, args.half, args.lead, args.readers, args.first, costs).all()
    for i, (a, b) in enumerate(chats_of(run)):
        part = {name: v[a:b] for name, v in s.items()}
        seconds = part["step"].sum() / 1e3
        print(f"chat {i}: {b - a} tokens in {seconds:.1f} s = {(b - a) / seconds:.2f} tok/s" + (f"      engine: {(b - a) / run['step'][a:b].sum():.2f}" if as_recorded else ""))
    report("all chats", s, run if as_recorded else None)
    if as_recorded:
        check(s, run)


# Self-checks, small enough to do by hand; the first three are the engine's own unit tests.
def _checks():
    # tiers.rs: one layer of 5 experts, 2 used per token: (0,1) (0,2) (0,3) (2,1).
    in_vram, recent = plan((1, 5, np.array([0, 1, 0, 2, 0, 3, 2, 1])), 1)
    assert in_vram.tolist() == [True, False, False, False, False] and recent.tolist() == [3, 2, 1]
    # tiers.rs: two layers of 4 experts; expert 1 used 4 times, 2 once, 5 three times, 6 twice.
    r = Recent(8)
    r.token([1, 1, 1, 1, 2, 5, 5, 5, 6, 6])
    mask = lambda ids: np.isin(np.arange(8), ids)
    assert r.of(1) == 4.0 and trades(r, [1, 2, 5], mask([0, 3, 6]), 4, 4) == [(1, 0)] and trades(r, [1, 2, 5], mask([0, 3, 6]), 4, 0) == []
    for _ in range(int(HALF)):
        r.token([])
    assert r.of(1) == 2.0 and trades(r, [1], mask([0]), 4, 4) == []
    r.token([2, 2, 2, 7, 7, 7, 7])
    assert trades(r, [2, 7], mask([0, 4]), 4, 4) == [(7, 4), (2, 0)]
    # The SSD: a read alone takes its bytes at `one`; an expert's three share `total`; a fourth waits for a thread of two.
    d = Disk(4, 6.0, 3.0, 6.0, readers=3)
    d.loading = False
    d.queue.append(0)
    d.pending[0] = 1
    d.wait([0])
    assert d.t == 2.0
    d.start(1)
    d.wait([1])
    assert d.t == 5.0
    d.readers = 2
    d.start(2)  # two reads at 3 bytes per ms each, done at 7; the third alone, done at 9
    d.advance(1.0)
    assert d.t == 6.0 and d.pending[2] == 3
    d.wait([2])
    assert d.t == 9.0
    # The store: three slots; 0 1 2 fill them, 0 is used again, so 3 takes the place of 1; a given slot is the next filled.
    s = Store(8, 3, Disk(3, 1.0, 1.0, 1.0))
    for ids in ([0], [1], [2], [0], [3]):
        s.get(ids)
    assert s.owner == [0, 3, 2] and not s.holds(1)
    s.pin(2)
    s.give(2)
    s.prefetch([5])
    assert s.owner == [0, 3, 5] and s.read_ahead == [1, 0]


_checks()

if __name__ == "__main__":
    main(sys.argv[1:])
