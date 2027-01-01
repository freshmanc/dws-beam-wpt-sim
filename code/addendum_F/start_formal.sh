#!/bin/bash
# 正式段(种子 83000–83079):附录第二次冻结以后才能启动。只启动一次:bash start_formal.sh
# spec 参数没填、附录/哈希/代码版本对不上时,第一步就拒绝。不揭盲:日志和核查只有计数。预测量缓存也在 --formal 放行后才做。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" != inner ]; then
  if pgrep -f '(F_run|add_run)\.py (run|cache)|F_checks\.py loops|start_(dev|formal|reg)\.sh inner' >/dev/null; then echo "已有补充 E/F 的进程在跑,不启动"; pgrep -af '(F_run|add_run)\.py|F_checks\.py|start_.*\.sh inner'; exit 1; fi
  python3 F_run.py run specs/F_formal.json out/F_formal.jsonl 8 --formal --dry || { echo "正式段不放行,没有启动任何东西"; exit 1; }
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_formal.sh" inner >> logs/formal.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/formal.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
st "正式段启动"
python3 F_run.py cache specs/F_formal.json 8 --formal >> logs/cache_F_formal.log 2>&1; st "正式段的预测量缓存完成"
python3 F_run.py check specs/F_formal.json out/F_formal.jsonl >/dev/null 2>&1 || python3 F_run.py run specs/F_formal.json out/F_formal.jsonl 8 --formal >> logs/F_formal.log 2>&1
python3 F_run.py check specs/F_formal.json out/F_formal.jsonl > logs/F_formal.check; st "F_formal 完成:$(cat logs/F_formal.check)"
sha256sum out/*.jsonl logs/*.log specs/*.json > logs/sha256_all.txt
st "正式段全部完成;揭盲用 F_summ.py formal,另行处理"
