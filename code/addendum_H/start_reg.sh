#!/bin/bash
# 规则 §8 的全部检查(只用开发种子 91000、91001)。只启动一次:bash start_reg.sh。每次都从头跑,旧输出移到 out/old_<时间>/。同时在跑的进程不超过 8 个。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PAT='([FGH]_run|add_run)\.py (run|cache|occ)|[FGH]_checks\.py (loops|occ|ref|fut|blind)|start_(dev|formal|reg)\.sh inner'
if [ "$1" != inner ]; then
  if pgrep -f "$PAT" >/dev/null; then echo "已有补充 E/F/G/H 的进程在跑,不启动"; pgrep -af "$PAT"; exit 1; fi
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_reg.sh" inner >> logs/reg.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/reg.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
rm -f logs/reg.verdict; rm -rf cache_fut cache_occ
old="out/old_$(date +%m%d_%H%M%S)"
for x in out/REG_* out/REF_*; do if [ -e "$x" ]; then mkdir -p "$old"; mv "$x" "$old/"; fi; done
run() { python3 H_run.py run "specs/$1.json" "out/$1.jsonl" 8 > "logs/$1.log" 2>&1; python3 H_run.py check "specs/$1.json" "out/$1.jsonl" > "logs/$1.check"; st "$1 完成:$(cat "logs/$1.check")"; }
st "检查启动"
python3 H_checks.py cfg > logs/reg_0_cfg.txt; st "$(tail -1 logs/reg_0_cfg.txt)"
python3 H_summ.py selftest > logs/reg_selftest.txt; st "$(tail -1 logs/reg_selftest.txt)"
for s in REG_base REG_scale; do python3 H_run.py occ specs/$s.json 8 > logs/occ_$s.log 2>&1; done
for s in REG_base REG_cond REG_scale; do python3 H_run.py cache specs/$s.json 8 > logs/cache_$s.log 2>&1; done
st "占用样本和预测量缓存完成"
run REG_base; run REG_cond; run REG_scale; run REG_memo40
python3 ../addendum_G/G_run.py run specs/REF_G.json out/REF_G.jsonl 8 > logs/REF_G.log 2>&1; st "addendum_G 的代码跑完"
for s in REF_cond REF_scale; do python3 H_checks.py ref specs/$s.json out/$s.jsonl 8 > logs/$s.log 2>&1; done; st "冻结的 run.py 跑完"
python3 H_checks.py main > logs/reg_1_main.txt; st "$(tail -1 logs/reg_1_main.txt)"
python3 H_checks.py occ 8 > logs/reg_2_occ.txt 2>&1; st "$(tail -1 logs/reg_2_occ.txt)"
python3 H_checks.py fut 8 > logs/reg_3_fut.txt 2>&1; st "$(tail -1 logs/reg_3_fut.txt)"
python3 H_checks.py blind 8 > logs/reg_4_blind.txt 2>&1; st "$(tail -1 logs/reg_4_blind.txt)"
python3 H_checks.py timing > logs/reg_5_timing.txt; st "$(tail -1 logs/reg_5_timing.txt)"
{ echo "全部通过 $(date '+%F %T')"; sha256sum *.py | sha256sum | cut -c1-64; } > logs/reg.verdict
st "检查全部通过"
