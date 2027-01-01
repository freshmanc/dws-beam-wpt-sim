"""Assemble a working directory in which the simulator and the frozen summary scripts run.

  python tools/make_workspace.py WORKDIR

The scripts expect sibling directories sim_v2/, addendum/, addendum_F/, addendum_G/, addendum_H/, each with its own specs/,
out/, params/ and report/. This script copies code/ to WORKDIR and puts the published raw outputs in place. Nothing in the
repository is modified. WORKDIR must not exist."""
import csv
import json
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PAIRS = [("E", "addendum"), ("F", "addendum_F"), ("G", "addendum_G"), ("H", "addendum_H")]


def make(w):
    shutil.copytree(os.path.join(ROOT, "code"), w, ignore=shutil.ignore_patterns("__pycache__"))
    with open(os.path.join(ROOT, "FILE_MAP.csv"), encoding="utf-8") as f:
        sha = {r["public_file"]: r for r in csv.DictReader(f)}
    reg = os.path.join(w, "PUBLIC_EDITS.json")
    with open(reg, encoding="utf-8") as f:
        edits = json.load(f)
    for k, d in PAIRS:
        src = os.path.join(ROOT, "results", "addendum_" + k)
        outs = src if k == "E" else os.path.join(src, "out")
        os.makedirs(os.path.join(w, d, "out"))
        for n in sorted(os.listdir(outs)):
            if n.endswith(".jsonl"):
                shutil.copy(os.path.join(outs, n), os.path.join(w, d, "out", n))
                r = sha[os.path.relpath(os.path.join(outs, n), ROOT).replace(os.sep, "/")]
                edits[f"{d}/out/{n}"] = dict(public_sha256=r["public_sha256"], original_sha256=r["original_sha256"],
                                             public_sha1=r["public_sha1"], original_sha1=r["original_sha1"])
        for sub in ("params", "report"):
            if os.path.isdir(os.path.join(src, sub)):
                shutil.copytree(os.path.join(src, sub), os.path.join(w, d, sub))
    shutil.copytree(os.path.join(ROOT, "results", "main"), os.path.join(w, "s7_formal", "out"))
    with open(reg, "w", encoding="utf-8") as f:
        json.dump(edits, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or os.path.exists(sys.argv[1]):
        raise SystemExit(__doc__)
    make(os.path.abspath(sys.argv[1]))
    print("workspace ready:", os.path.abspath(sys.argv[1]))
