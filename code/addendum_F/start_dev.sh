#!/bin/bash
# 开发段(只用种子 91000–91019):选参 → select → 确认 → 丙版对补充 E 逐位核对 → adopt。只启动一次:bash start_dev.sh
# 每一步先查是否已完成,断了可以重新启动续跑;任何一步出错、核对不同或触发停止条件,就写 logs/dev.status 并退出。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" != inner ]; then
  if pgrep -f '(F_run|add_run)\.py (run|cache)|F_checks\.py loops|start_(dev|formal|reg)\.sh inner' >/dev/null; then echo "已有补充 E/F 的进程在跑,不启动"; pgrep -af '(F_run|add_run)\.py|F_checks\.py|start_.*\.sh inner'; exit 1; fi
  grep -q "^全部通过" logs/reg.verdict 2>/dev/null || { echo "代码检查没有全部通过(logs/reg.verdict),不启动"; exit 1; }
  [ "$(sed -n 2p logs/reg.verdict)" = "$(sha256sum *.py | sha256sum | cut -c1-64)" ] || { echo "代码检查以后 .py 改过,先重跑 start_reg.sh"; exit 1; }
  python3 F_run.py run specs/F_tune_soc.json out/F_tune_soc.jsonl 8 --dry || { echo "选参不放行,没有启动任何东西"; exit 1; }
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_dev.sh" inner >> logs/dev.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/dev.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
run() { python3 F_run.py check "specs/$1.json" "out/$1.jsonl" >/dev/null 2>&1 || python3 F_run.py run "specs/$1.json" "out/$1.jsonl" 8 >> "logs/$1.log" 2>&1; python3 F_run.py check "specs/$1.json" "out/$1.jsonl" > "logs/$1.check"; st "$1 完成:$(cat "logs/$1.check")"; }
cache() { python3 F_run.py cache "specs/$1.json" 8 >> "logs/cache_$1.log" 2>&1; st "$1 的预测量缓存完成"; }
st "开发段启动"
run F_tune_soc; run F_tune_greedy
cache F_tune_gpred; run F_tune_gpred
python3 F_summ.py select; st "选参完成"
cache F_confirm; run F_confirm
python3 F_summ.py nscheck; st "丙版对补充 E 逐位相同"
python3 F_summ.py adopt
st "开发段全部完成;下一步:填附录、第二次冻结(python3 F_run.py manifest 给出机器可读行)"
