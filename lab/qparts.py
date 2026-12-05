"""Where two traces (KEYHOLE_TRACE) of steps first part in their picks, and whether that is a tie.
python lab/qparts.py A.txt B.txt
A step's line: S pos layer x HASH sum HASH cpu N read M picks e:w,e:w,...
"""
import sys


def read(path):
    rows = {}
    for line in open(path):
        f = line.split()
        if f and f[0] == "S" and "picks" in f:
            picks = [p.split(":") for p in f[f.index("picks") + 1].split(",")]
            rows[(int(f[1]), int(f[2]))] = [(int(e), float(w)) for e, w in picks]
    return rows


a, b = read(sys.argv[1]), read(sys.argv[2])
keys = sorted(set(a) & set(b))
differ = [k for k in keys if {e for e, _ in a[k]} != {e for e, _ in b[k]}]
print(f"{len(keys)} layers of steps in both; the picks differ in {len(differ)}")
for k in differ[:3]:
    ea, eb = dict(a[k]), dict(b[k])
    only_a, only_b = sorted(set(ea) - set(eb)), sorted(set(eb) - set(ea))
    shared = max(abs(ea[e] - eb[e]) for e in set(ea) & set(eb))
    print(f"  position {k[0]} layer {k[1]}: only in A {[(e, ea[e]) for e in only_a]}, only in B {[(e, eb[e]) for e in only_b]}; the others' weights differ by {shared:.1e} at most")
    print(f"    A's lowest weight {min(ea.values()):.6f}, B's {min(eb.values()):.6f}")
