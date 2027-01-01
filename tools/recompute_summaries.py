"""Recompute every test and summary file from the raw outputs with the frozen summary scripts, and compare with results/.

  python tools/recompute_summaries.py WORKDIR

WORKDIR must come from tools/make_workspace.py. No simulation is run. Files are compared byte by byte; where a file differs
only in floating-point digits (another numpy or platform), the largest relative difference is printed."""
import json
import math
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES = os.path.join(ROOT, "results")
SUMM = os.path.join(ROOT, "analysis", "summaries")


def sh(args, cwd, stdout=None):
    q = subprocess.run([sys.executable, "-B", *args], cwd=cwd, capture_output=True, text=True)
    if q.returncode:
        raise SystemExit(f"{args} failed:\n{q.stdout[-1500:]}\n{q.stderr[-3000:]}")
    if stdout:
        with open(stdout, "w", encoding="utf-8") as f:
            f.write(q.stdout)


def gap(a, b):
    """Largest relative difference of two JSON values, inf if the structure or any text differs."""
    if isinstance(a, dict) and isinstance(b, dict):
        return max([gap(a[k], b[k]) for k in a], default=0.0) if a.keys() == b.keys() else math.inf
    if isinstance(a, list) and isinstance(b, list):
        return max([gap(x, y) for x, y in zip(a, b)], default=0.0) if len(a) == len(b) else math.inf
    if isinstance(a, bool) or isinstance(b, bool) or not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return 0.0 if a == b else math.inf
    return 0.0 if a == b or (a != a and b != b) else abs(a - b) / max(abs(a), abs(b))


def main(w):
    new, pairs = os.path.join(w, "new"), []
    os.makedirs(new, exist_ok=True)
    sim, raw = os.path.join(w, "sim_v2"), os.path.join(w, "s7_formal", "out")
    sh(["summ_s6.py", raw, "--code", "a2a4f352f7ba", "--report", os.path.join(new, "test_summary")], sim)
    sh([os.path.join(SUMM, "desc_s7.py"), raw, os.path.join(new, "test_summary.json"), os.path.join(new, "descriptive_summary")], w)
    sh([os.path.join(SUMM, "diag_p2.py"), os.path.join(new, "prop2_diagnostics.json")], w)
    sh([os.path.join(SUMM, "r25_rev1_1_eval.py"), os.path.join(RES, "main", "R25.jsonl"), os.path.join(RES, "small_instances_rerun", "R25_methods.jsonl"),
        os.path.join(new, "R25_rev1_1_results.json")], w)
    for n in ("test_summary.json", "test_summary.md", "descriptive_summary.json", "prop2_diagnostics.json"):
        pairs.append((os.path.join(new, n), os.path.join(RES, "main_summary", n)))
    pairs.append((os.path.join(new, "R25_rev1_1_results.json"), os.path.join(RES, "small_instances_rerun", "R25_rev1_1_results.json")))
    for k, d, script, cmds in (("E", "addendum", "add_summ.py", ("e1", "e2", "combine", "e3")), ("F", "addendum_F", "F_summ.py", ("select", "adopt", "formal")),
                               ("G", "addendum_G", "G_summ.py", ("select1", "select2", "adopt", "formal")), ("H", "addendum_H", "H_summ.py", ("formal",))):
        for sub in ("params", "report"):
            p = os.path.join(w, d, sub)
            for n in sorted(os.listdir(p)) if os.path.isdir(p) else []:
                if n not in ("E1_c.json", "F_nscheck.json"):                        # E1_c needs unpublished per-slot scores; F_nscheck is a separate check
                    os.remove(os.path.join(p, n)) if not (k == "E" and sub == "params") else None
        for c in cmds:
            sh([script, c], os.path.join(w, d))
        src = os.path.join(RES, "addendum_" + k)
        for sub in ("params", "report"):
            if not os.path.isdir(os.path.join(src, sub)):
                continue
            keep = os.path.join(new, d, sub)
            shutil.rmtree(keep, ignore_errors=True); shutil.move(os.path.join(w, d, sub), keep)
            shutil.copytree(os.path.join(src, sub), os.path.join(w, d, sub))        # later addenda read (and hash) the published earlier reports
            pairs += [(os.path.join(keep, n), os.path.join(src, sub, n)) for n in sorted(os.listdir(os.path.join(src, sub)))]
    bad = 0
    for a, b in pairs:
        with open(a, "rb") as f, open(b, "rb") as g:
            A, B = f.read(), g.read()
        lab = os.path.relpath(b, ROOT)
        if A == B:
            print("identical        ", lab)
        else:
            g_ = gap(json.loads(A), json.loads(B)) if b.endswith(".json") else math.inf
            bad += g_ > 1e-9
            print(f"{'rounding only' if g_ <= 1e-9 else 'DIFFERENT'}     {lab}  max relative difference {g_:.1e}")
    print(f"{len(pairs)} files compared, {bad} different")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(os.path.abspath(sys.argv[1])))
