#!/bin/bash
# 规则 §8 第 1、2、3、4、6、7、8 项检查 + 冒烟和计时(只用开发种子 91000、91001)。只启动一次:bash start_reg.sh。每次都从头跑,旧输出移到 out/old_<时间>/。
# 第 5 项(确认段对冻结代码)在 start_dev.sh 里做。同时在跑的进程始终不超过 8 个。日志和状态里没有 J 的比较。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" != inner ]; then
  if pgrep -f '(F_run|G_run|add_run)\.py (run|cache|occ)|[FG]_checks\.py (loops|occ|ref)|start_(dev|formal|reg)\.sh inner' >/dev/null; then echo "已有补充 E/F/G 的进程在跑,不启动"; pgrep -af '(F_run|G_run|add_run)\.py (run|cache|occ)|[FG]_checks\.py (loops|occ|ref)|start_(dev|formal|reg)\.sh inner'; exit 1; fi
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_reg.sh" inner >> logs/reg.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/reg.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
rm -f logs/reg.verdict; rm -rf ref_cache; mkdir -p ref_cache
old="out/old_$(date +%m%d_%H%M%S)"
for f in REG_main REG_pairs REF_frozen REF_F SMOKE_G SMOKE_time; do for x in "out/$f.jsonl" "out/$f.sched" "out/$f.jsonl.HALTED"; do if [ -e "$x" ]; then mkdir -p "$old"; mv "$x" "$old/"; fi; done; done
run() { python3 G_run.py run "specs/$1.json" "out/$1.jsonl" "$2" > "logs/$1.log" 2>&1; python3 G_run.py check "specs/$1.json" "out/$1.jsonl" > "logs/$1.check"; st "$1 完成:$(cat "logs/$1.check")"; }
st "检查启动"
python3 G_summ.py selftest > logs/reg_8_selftest.txt; st "$(tail -1 logs/reg_8_selftest.txt)"
python3 G_run.py occ specs/REG_occ.json 8 > logs/occ_REG.log 2>&1; st "占用样本完成"
run SMOKE_G 2 & a=$!
run SMOKE_time 2 & b=$!
python3 G_checks.py occ 4 > logs/reg_2_occ.txt 2>&1 & c=$!
wait $a; wait $b
run REG_pairs 4
python3 G_run.py regress out/REG_pairs.jsonl > logs/reg_36_pairs.txt; st "$(tail -1 logs/reg_36_pairs.txt)"
wait $c; st "$(tail -1 logs/reg_2_occ.txt)"
python3 G_checks.py loops 8 > logs/reg_4_loops.txt 2>&1; st "$(tail -1 logs/reg_4_loops.txt)"
run REG_main 8
python3 ../addendum_F/F_run.py run specs/REF_F.json out/REF_F.jsonl 8 > logs/REF_F.log 2>&1; st "addendum_F 的代码跑完"
python3 G_checks.py ref specs/REF_frozen.json out/REF_frozen.jsonl 8 > logs/REF_frozen.log 2>&1; st "冻结的 run.py 跑完"
python3 G_checks.py main > logs/reg_1_main.txt; st "$(tail -1 logs/reg_1_main.txt)"
{ echo "全部通过 $(date '+%F %T')"; sha256sum *.py | sha256sum | cut -c1-64; } > logs/reg.verdict
st "检查全部通过"
