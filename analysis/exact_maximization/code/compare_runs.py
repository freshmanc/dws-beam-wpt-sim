"""Compare output files of drive.py value by value, without the wall-clock fields.

  python compare_runs.py NEW OLD      (two .json or .npy files, or two directories: every result file of NEW is compared with OLD)

Ignored fields: "s", "s_milp" (solver time per slot) and "wall". Everything else must be equal bit by bit. Exit code 1 on a difference."""
import json
import os
import sys

import numpy as np

TIMING = {"s", "s_milp", "wall"}


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted((a.keys() | b.keys()) - TIMING):
            if k in a and k in b:
                diff(a[k], b[k], f"{path}/{k}", out)
            else:
                out.append(f"{path}/{k}: only in one file")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    else:
        out.append(None)                                   # counts one compared value
        if type(a) is not type(b) or not (a == b or (a != a and b != b)):
            out.append(f"{path}: {str(a)[:40]} != {str(b)[:40]}")


def compare(p, q):
    if p.endswith(".npy"):
        a, b = np.load(p), np.load(q)
        return a.size, ([] if a.dtype == b.dtype and np.array_equal(a, b) else ["arrays differ"])
    out = []
    with open(p) as f, open(q) as g:
        diff(json.load(f), json.load(g), "", out)
    return out.count(None), [x for x in out if x]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    A, B = sys.argv[1:]
    pairs = [(os.path.join(A, n), os.path.join(B, n)) for n in sorted(os.listdir(A)) if n.endswith((".json", ".npy"))] if os.path.isdir(A) else [(A, B)]
    bad = 0
    for p, q in pairs:
        n, d = compare(p, q)
        bad += bool(d)
        print(f"{'DIFFERENT' if d else 'identical'}  {os.path.basename(p)}  {n} values", *d[:5])
    print(f"{len(pairs)} files compared, {bad} different")
    sys.exit(1 if bad or not pairs else 0)
