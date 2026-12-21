#!/usr/bin/env bash
# Regenerate all tables and figures of the evaluation section from the included results.
set -e
cd "$(dirname "$0")"
export FIG_LANG=en FIG_OUT="$PWD/figures/output" MPLBACKEND=Agg
mkdir -p "$FIG_OUT"
(cd figures/scripts && python mk_eval.py)
(cd figures/scripts/scene2 && python mkfig.py)
(cd figures/scripts/demo && python mkfig.py)
echo "done: $FIG_OUT"
