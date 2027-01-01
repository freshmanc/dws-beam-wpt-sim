#!/bin/bash
# 开发段(只用种子 91000–91019):E3 → E1 定标、扫描、定网格 → E2 选参、确认、定采用版。只启动一次:bash start_dev.sh
# 每一步先查是否已完成,断了可以重新启动续跑;任何一步出错或触发 §5.4 停止条件就写 logs/dev.status 并退出。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1
if [ "$1" != inner ]; then
  if pgrep -f 'add_run\.py (run|cache)|start_(dev|formal|reg)\.sh inner' >/dev/null; then echo "已有本补充的进程在跑,不启动"; pgrep -af 'add_run\.py|start_.*\.sh inner'; exit 1; fi
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_dev.sh" inner >> logs/dev.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/dev.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
run() { python3 add_run.py check "specs/$1.json" "out/$1.jsonl" >/dev/null 2>&1 || python3 add_run.py run "specs/$1.json" "out/$1.jsonl" 8 >> "logs/$1.log" 2>&1; python3 add_run.py check "specs/$1.json" "out/$1.jsonl" > "logs/$1.check"; st "$1 完成"; }
cache() { python3 add_run.py cache "specs/$1.json" 8 >> "logs/cache_$1.log" 2>&1; st "$1 的预测量缓存完成"; }
st "开发段启动"
run E3_diag; python3 add_summ.py e3
run E1_calib; python3 add_summ.py calib
run E1_scan
for i in 1 2 3; do
  rc=0; python3 add_summ.py grid || rc=$?
  [ $rc -eq 0 ] && break
  if [ $rc -ne 3 ] || [ $i -gt 2 ]; then st "停下:定网格返回码 $rc(第 $i 轮)"; exit 1; fi
  run E1_scan_ext$i
done
run E2_tune_soc; run E2_tune_greedy
cache E2_tune_gpred; run E2_tune_gpred
python3 add_summ.py select
cache E2_confirm; run E2_confirm
python3 add_summ.py adopt
st "开发段全部完成;下一步:填附录、第二次冻结(python3 add_run.py manifest 给出机器可读行)"
