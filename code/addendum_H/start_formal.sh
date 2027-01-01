#!/bin/bash
# 正式段(种子 85000–85039)。规则文件和附录都冻结以后才能启动,少一样就在第一步拒绝。只启动一次:bash start_formal.sh
# 不揭盲:日志和核查只有计数。占用样本和预测量缓存也在 --formal 放行后才做。断了可以重新启动续跑。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PAT='([FGH]_run|add_run)\.py (run|cache|occ)|[FGH]_checks\.py (loops|occ|ref|fut|blind)|start_(dev|formal|reg)\.sh inner'
SPECS="H_cond H_scale"
if [ "$1" != inner ]; then
  if pgrep -f "$PAT" >/dev/null; then echo "已有补充 E/F/G/H 的进程在跑,不启动"; pgrep -af "$PAT"; exit 1; fi
  grep -Eq '^PREREG_SHA = "[0-9a-f]{64}"' H_run.py || { echo "规则文件还没冻结(H_run.py 里没有冻结哈希),不启动"; exit 1; }
  for f in PREREG_ADDENDUM_H_v1.md PREREG_ADDENDUM_H_v1.sha256 PREREG_ADDENDUM_H_v1_附录.md PREREG_ADDENDUM_H_v1_附录.sha256; do [ -f "$f" ] || { echo "缺 $f,不启动"; exit 1; }; done
  grep -q "^全部通过" logs/reg.verdict 2>/dev/null || { echo "代码检查没有全部通过(logs/reg.verdict),不启动"; exit 1; }
  # 冻结时要把规则文件的 SHA-256 填进 H_run.py 的 PREREG_SHA;除这一行外,.py 必须和检查时一样
  [ "$(sed -n 2p logs/reg.verdict)" = "$(for f in *.py; do sed 's/^PREREG_SHA = "[0-9a-f]*"/PREREG_SHA = ""/' "$f" | sha256sum | sed "s/-$/$f/"; done | sha256sum | cut -c1-64)" ] || { echo "代码检查以后 .py 改过(PREREG_SHA 以外),先重跑 start_reg.sh"; exit 1; }
  for s in $SPECS; do python3 H_run.py run specs/$s.json out/$s.jsonl 8 --formal --dry || { echo "正式段不放行,没有启动任何东西"; exit 1; }; done
  mkdir -p logs out
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_formal.sh" inner >> logs/formal.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/formal.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
st "正式段启动"
for s in $SPECS; do
  python3 H_run.py occ specs/$s.json 8 --formal >> logs/occ_$s.log 2>&1
  python3 H_run.py cache specs/$s.json 8 --formal >> logs/cache_$s.log 2>&1; st "$s 的占用样本和预测量缓存完成"
done
for s in $SPECS; do
  python3 H_run.py check specs/$s.json out/$s.jsonl >/dev/null 2>&1 || python3 H_run.py run specs/$s.json out/$s.jsonl 8 --formal >> logs/$s.log 2>&1
  python3 H_run.py check specs/$s.json out/$s.jsonl > logs/$s.check; st "$s 完成:$(cat logs/$s.check)"
done
sha256sum out/*.jsonl logs/*.log specs/*.json > logs/sha256_all.txt
st "正式段全部完成;揭盲用 H_summ.py formal,另行处理"
