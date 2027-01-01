#!/bin/bash
# §1.4 逐位回归 + 冒烟(只用开发种子)。只启动一次:bash start_reg.sh
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1
if pgrep -f 'add_run\.py (run|cache)' >/dev/null; then echo "已有 add_run.py 在跑,不启动"; exit 1; fi
[ "$1" = inner ] || { setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_reg.sh" inner > logs/reg.out 2>&1 < /dev/null & echo "已启动 pid $!"; exit 0; }
set -e
run() { python3 add_run.py run "specs/$1.json" "out/$1.jsonl" "$2" > "logs/$1.log" 2>&1; }
python3 add_run.py cache specs/REG_gpred60.json 2 > logs/REG_cache.log 2>&1
run REG_main 8
run REG_rejoin 8
run REG_gpred300 1 & a=$!
run REG_gpred10 1 & b=$!
run REG_gpred60 4 & c=$!
wait $a; wait $b; wait $c
run SMOKE_E2 1; run SMOKE_E3 2
python3 add_run.py regress out/REG_main.jsonl out/REG_rejoin.jsonl out/REG_gpred60.jsonl out/REG_gpred10.jsonl out/REG_gpred300.jsonl > logs/REG_report.txt || true
echo REG_CHAIN_DONE
