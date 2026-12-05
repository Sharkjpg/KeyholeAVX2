"""Frontier sweep: bytes of weights read per token against output drift.

    python lab/archive/frontier.py                  # self-check, exact baseline, sweep -> results/archive/frontier.csv
    python lab/archive/frontier.py --baseline-only  # self-check and exact baseline only

Finished rows are kept between runs, so a sweep can be extended or resumed.

Two families of rows, each with its own control:
  uniform  every quantizable weight at the same precision. The control is
           "the same model, harder quantization".
  experts  only the experts are quantized; attention and lm_head stay at fp16. This is the
           engine's view: the fixed weights sit in VRAM, and only expert bytes are scarce.
Row kinds: "exact" is the fp16 baseline, "control" is quantization and nothing else, the
rest are tricks. Every trick row carries the control it has to beat, two ways:
  control_kl_at_equal_bytes  the most precise control of its family that fits in the same
                             bytes per token (a model that was actually run);
  control_kl_interpolated    log-linear in KL between the controls just above and just
                             below its bytes (an estimate of mixed-precision quantization).
beats_control uses the interpolated one. It is the stricter test: the first lets a trick
"win" against a control that uses far fewer bytes.
"""
import argparse
import csv
import json
import math
import time

from lab import REF, ROOT, Lab, Trick, bpw
from tricks import DropExperts, TopK

OUT = ROOT / "results/archive/frontier.csv"
ROWS = ROOT / "results/cache/frontier_rows.json"
BITS = [8, 6, 5, 4, 3, 2]
TAUS = [0.1, 0.2, 0.3, 0.5, 0.7]
KS = [6, 5, 4, 2]
COLUMNS = [
    "family", "kind", "trick", "bits", "rest_bits", "bpw", "tokens", "bytes_per_token", "expert_bytes_per_token",
    "experts_per_layer", "kl", "top1_agree", "ppl", "ppl_delta_pct", "control_kl_at_equal_bytes",
    "control_kl_interpolated", "beats_control", "pareto",
]


def tricks():
    for renorm in (False, True):
        for tau in TAUS:
            yield "drop", DropExperts(tau, renorm)
        for k in KS:
            yield "topk", TopK(k, renorm)


def configs(uniform_bits, expert_bits):
    """(kind, expert bits, bits of the rest, trick)"""
    yield "exact", 16, 16, Trick()
    for bits in BITS:
        yield "control", bits, bits, Trick()
    for bits in uniform_bits:
        for kind, trick in tricks():
            yield kind, bits, bits, trick
    for bits in BITS:
        yield "control", bits, 16, Trick()
    for bits in expert_bits:
        for kind, trick in tricks():
            yield kind, bits, 16, trick


def finish(rows):
    """Fill in the derived columns and write the CSV: change in perplexity, the control at
    equal bytes, and whether the row is on its family's Pareto frontier of bytes against KL."""
    exact = next(r for r in rows if r["kind"] == "exact")
    for r in rows:
        r["family"] = "exact" if r["kind"] == "exact" else "uniform" if r["rest_bits"] == r["bits"] else "experts"
        r["bpw"] = bpw(r["bits"])
        r["ppl_delta_pct"] = 100 * (r["ppl"] / exact["ppl"] - 1)
    for r in rows:
        family = [o for o in rows if o["family"] in (r["family"], "exact")]
        size, kl = r["bytes_per_token"], r["kl"]
        controls = sorted((o["bytes_per_token"], o["kl"]) for o in family if o["kind"] in ("exact", "control"))
        below = [c for c in controls if c[0] <= size]
        above = [c for c in controls if c[0] >= size]
        r["control_kl_at_equal_bytes"] = r["control_kl_interpolated"] = r["beats_control"] = ""
        if below:
            (b0, k0), (b1, k1) = below[-1], above[0]  # the exact row is always above
            t = (size - b0) / (b1 - b0) if b1 > b0 else 0.0
            r["control_kl_at_equal_bytes"] = k0
            r["control_kl_interpolated"] = math.exp((1 - t) * math.log(max(k0, 1e-9)) + t * math.log(max(k1, 1e-9)))
            if r["kind"] not in ("exact", "control"):
                r["beats_control"] = int(kl < r["control_kl_interpolated"])
        r["pareto"] = int(
            not any(
                o["bytes_per_token"] <= size and o["kl"] <= kl and (o["bytes_per_token"] < size or o["kl"] < kl)
                for o in family
            )
        )
    ROWS.write_text(json.dumps(rows))
    with open(OUT, "w", newline="") as f:
        out = csv.DictWriter(f, COLUMNS)
        out.writeheader()
        out.writerows(sorted(rows, key=lambda r: (r["family"], -r["bytes_per_token"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", help="cuda or cpu (default: cuda if PyTorch can use the GPU)")
    ap.add_argument("--batch", type=int, help="sequences per forward pass")
    ap.add_argument("--seqs", type=int, default=32)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--uniform-bits", default="8,4", help="precisions to run the tricks at, uniform family")
    ap.add_argument("--expert-bits", default="4", help="precisions to run the tricks at, experts family")
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    lab = Lab(args.device, args.batch)
    ids = lab.eval_ids(args.seqs, args.length)
    print(f"loaded on {lab.device} in {time.time() - t0:.0f} s; eval set {tuple(ids.shape)}", flush=True)
    print(f"selfcheck ok: MoE block matches transformers, relative error {lab.selfcheck(ids):.1e}", flush=True)

    # Keep finished rows from an earlier run on the same eval set; redo everything otherwise.
    rows = json.loads(ROWS.read_text()) if ROWS.exists() and REF.exists() and not args.baseline_only else []
    if not rows or rows[0]["tokens"] != ids.numel():
        rows = []
    done = {(r["kind"], r["trick"], r["bits"], r["rest_bits"]) for r in rows}
    split = lambda s: [int(b) for b in s.split(",") if b]
    for kind, bits, rest_bits, trick in configs(split(args.uniform_bits), split(args.expert_bits)):
        if (kind, trick.name, bits, rest_bits) in done:
            continue
        t0 = time.time()
        row = {"kind": kind, **lab.score(ids, trick, bits, rest_bits, reference=kind == "exact")}
        print(
            f"{kind:8} {row['trick']:22} experts {bits:2} bit, rest {rest_bits:2} bit  "
            f"{row['bytes_per_token'] / 2**30:6.3f} GiB/tok  experts {row['experts_per_layer']:.2f}  "
            f"KL {row['kl']:.5f}  top1 {row['top1_agree']:.4f}  ppl {row['ppl']:.3f}  ({time.time() - t0:.0f} s)",
            flush=True,
        )
        if args.baseline_only:
            break
        rows.append(row)
        finish(rows)  # rewritten after every config, so a long run can be read while it goes
