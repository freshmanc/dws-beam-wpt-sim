#!/bin/bash
# 正式段(种子 82000–82079):附录第二次冻结以后才能启动。只启动一次:bash start_formal.sh
# spec 参数没填、附录/哈希/代码版本对不上时,第一步就拒绝。不揭盲:日志和核查只有计数。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1
if [ "$1" != inner ]; then
  if pgrep -f 'add_run\.py (run|cache)|start_(dev|formal|reg)\.sh inner' >/dev/null; then echo "已有本补充的进程在跑,不启动"; pgrep -af 'add_run\.py|start_.*\.sh inner'; exit 1; fi
  for s in E1_formal_A E1_formal_lin E2_formal; do python3 add_run.py run "specs/$s.json" "out/$s.jsonl" 8 --formal --dry || { echo "$s 不能跑,没有启动任何东西"; exit 1; }; done
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_formal.sh" inner >> logs/formal.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/formal.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
run() { python3 add_run.py check "specs/$1.json" "out/$1.jsonl" >/dev/null 2>&1 || python3 add_run.py run "specs/$1.json" "out/$1.jsonl" 8 --formal >> "logs/$1.log" 2>&1; python3 add_run.py check "specs/$1.json" "out/$1.jsonl" > "logs/$1.check"; st "$1 完成:$(cat logs/$1.check)"; }
st "正式段启动"
run E1_formal_A; run E1_formal_lin
python3 add_run.py cache specs/E2_formal.json 8 --formal >> logs/cache_E2_formal.log 2>&1; st "E2 正式段的预测量缓存完成"
run E2_formal
sha256sum out/*.jsonl logs/*.log specs/*.json > logs/sha256_all.txt
st "正式段全部完成;揭盲用 add_summ.py e1 / e2 / combine,另行处理"
