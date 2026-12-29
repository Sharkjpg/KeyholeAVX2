"""How far one way of reading a prompt is from another, by what `keyhole-engine score` kept of each.

    $E score MODEL WARM TEXT.bin A.bin --at 32768 --ctx 65536 --ram-gb 20                       # one way
    KEYHOLE_READ16=1 $E score MODEL WARM TEXT.bin B.bin --at 32768 --ctx 65536 --ram-gb 20      # another
    python -I lab/nemoscore.py A.bin B.bin [A2.bin B2.bin ...]

Of each row the file has the likelihood of the text's own next token (nats), the logarithm of the sum of all exponentials, and the 1,024 greatest logits
with their tokens. A token that is among A's and not among B's counts with B's least likely one, so the distance (KL) is a little too small, not too large,
where the two differ much.
"""
import math
import struct
import sys

import numpy as np


def rows(path):
    with open(path, "rb") as f:
        held = f.read()
    count, kept = struct.unpack("<II", held[:8])
    words = np.frombuffer(held, dtype="<u4", offset=8).reshape(count, 2 + 2 * kept)
    floats = words.view("<f4").astype(float)
    return floats[:, 0], floats[:, 1], words[:, 2::2], floats[:, 3::2]


def line(name, more, distances, same):
    print(f"{name}: {len(more)} rows, {more.mean():+.4f} +- {more.std() / math.sqrt(len(more)):.4f} nats at the text's own next token, "
          f"the same most likely token {100 * same / len(more):.1f}%, mean KL {distances.mean():.2e} (median {np.median(distances):.1e})")


def main(paths):
    if not paths or len(paths) % 2:
        sys.exit(__doc__)
    all_more, all_distances, all_same = [], [], 0
    for a, b in zip(paths[::2], paths[1::2]):
        (own_a, sum_a, ids_a, logits_a), (own_b, sum_b, ids_b, logits_b) = rows(a), rows(b)
        distances = []
        for r in range(len(own_a)):
            p, q = logits_a[r] - sum_a[r], logits_b[r] - sum_b[r]
            of_b = dict(zip(ids_b[r].tolist(), q.tolist()))
            distances.append(float((np.exp(p) * (p - np.array([of_b.get(t, q.min()) for t in ids_a[r].tolist()]))).sum()))
        more, distances, same = own_b - own_a, np.array(distances), int((ids_a[:, 0] == ids_b[:, 0]).sum())
        line(b, more, distances, same)
        all_more.append(more)
        all_distances.append(distances)
        all_same += same
    if len(paths) > 2:
        line("all", np.concatenate(all_more), np.concatenate(all_distances), all_same)


main(sys.argv[1:])
