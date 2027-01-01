#!/bin/bash
# 规则 §8 第 1、2、3、5 项检查 + 冒烟(只用开发种子 91000、91001)。只启动一次:bash start_reg.sh。每次都从头跑,旧输出移到 out/old_<时间>/。
# 第 4 项(丙版对补充 E 的确认段)在 start_dev.sh 里做。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" != inner ]; then
  if pgrep -f '(F_run|add_run)\.py (run|cache)|F_checks\.py loops|start_(dev|formal|reg)\.sh inner' >/dev/null; then echo "已有补充 E/F 的进程在跑,不启动"; pgrep -af '(F_run|add_run)\.py|F_checks\.py|start_.*\.sh inner'; exit 1; fi
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_reg.sh" inner >> logs/reg.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/reg.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
rm -f logs/reg.verdict
old="out/old_$(date +%m%d_%H%M%S)"
for f in REG_spill REG_zero REF_frozen SMOKE_F; do for x in "out/$f.jsonl" "out/$f.sched" "out/$f.jsonl.HALTED"; do if [ -e "$x" ]; then mkdir -p "$old"; mv "$x" "$old/"; fi; done; done
st "检查启动"
python3 F_summ.py selftest > logs/reg_5_selftest.txt; st "5 汇总自检:$(tail -1 logs/reg_5_selftest.txt)"
python3 F_run.py run specs/SMOKE_F.json out/SMOKE_F.jsonl 1 > logs/SMOKE_F.log 2>&1; python3 F_run.py check specs/SMOKE_F.json out/SMOKE_F.jsonl > logs/SMOKE_F.check; st "冒烟:$(cat logs/SMOKE_F.check)"
python3 F_checks.py loops 8 > logs/reg_3_loops.txt; st "3 逐项循环:$(tail -1 logs/reg_3_loops.txt)"
python3 F_run.py run specs/REG_zero.json out/REG_zero.jsonl 8 > logs/REG_zero.log 2>&1
python3 F_run.py check specs/REG_zero.json out/REG_zero.jsonl > logs/REG_zero.check
python3 F_run.py regress out/REG_zero.jsonl > logs/reg_2_zero.txt; st "2 非对准项置零:$(tail -1 logs/reg_2_zero.txt)"
python3 F_run.py run specs/REG_spill.json out/REG_spill.jsonl 8 > logs/REG_spill.log 2>&1; python3 F_run.py check specs/REG_spill.json out/REG_spill.jsonl > logs/REG_spill.check; st "REG_spill 跑完"
python3 ../sim_v2/run.py specs/REF_frozen.json out/REF_frozen.jsonl 8 > logs/REF_frozen.log 2>&1; st "冻结的 run.py 跑完"
python3 F_checks.py frozen out/REG_spill.jsonl out/REF_frozen.jsonl > logs/reg_1_frozen.txt; st "1 对冻结代码:$(tail -1 logs/reg_1_frozen.txt)"
{ echo "全部通过 $(date '+%F %T')"; sha256sum *.py | sha256sum | cut -c1-64; } > logs/reg.verdict
st "检查全部通过"
