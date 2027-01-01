#!/bin/bash
# 开发段(只用种子 91000–91019):第一段选参 → 选 → 第二段选参 → 选 → 确认 → 对冻结代码逐位核对 → 采用。只启动一次:bash start_dev.sh
# 每一步先查是否已完成,断了可以重新启动续跑;任何一步出错、核对不同或触发停止条件,就写 logs/dev.status 并退出。
cd "$(dirname "$0")" || exit 9
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" != inner ]; then
  if pgrep -f '(F_run|G_run|add_run)\.py (run|cache|occ)|[FG]_checks\.py (loops|occ|ref)|start_(dev|formal|reg)\.sh inner' >/dev/null; then echo "已有补充 E/F/G 的进程在跑,不启动"; pgrep -af '(F_run|G_run|add_run)\.py (run|cache|occ)|[FG]_checks\.py (loops|occ|ref)|start_(dev|formal|reg)\.sh inner'; exit 1; fi
  grep -q "^全部通过" logs/reg.verdict 2>/dev/null || { echo "代码检查没有全部通过(logs/reg.verdict),不启动"; exit 1; }
  # 冻结时要把规则文件的 SHA-256 填进 G_run.py 的 PREREG_SHA;除这一行外,.py 必须和检查时一样
  [ "$(sed -n 2p logs/reg.verdict)" = "$(sed 's/^PREREG_SHA = "[0-9a-f]*"/PREREG_SHA = ""/' G_run.py > /tmp/G_run.$$; for f in *.py; do if [ $f = G_run.py ]; then sha256sum < /tmp/G_run.$$; else sha256sum < $f; fi | sed "s/-$/$f/"; done | sha256sum | cut -c1-64; rm -f /tmp/G_run.$$)" ] || { echo "代码检查以后 .py 改过(PREREG_SHA 以外),先重跑 start_reg.sh"; exit 1; }
  python3 G_run.py run specs/G_tune1.json out/G_tune1.jsonl 8 --dry || { echo "选参不放行,没有启动任何东西"; exit 1; }
  mkdir -p logs out ref_cache
  setsid nohup taskset -c 5-9,15-17 bash "$PWD/start_dev.sh" inner >> logs/dev.out 2>&1 < /dev/null &
  echo "已启动 pid $!"; exit 0
fi
st() { echo "$(date '+%F %T') $*" >> logs/dev.status; }
trap 'st "停下:第 $LINENO 行 $BASH_COMMAND"' ERR
set -Ee
occ() { python3 G_run.py occ "specs/$1.json" 8 >> "logs/occ_$1.log" 2>&1; st "$1 的占用样本完成"; }
run() { python3 G_run.py check "specs/$1.json" "out/$1.jsonl" >/dev/null 2>&1 || python3 G_run.py run "specs/$1.json" "out/$1.jsonl" 8 >> "logs/$1.log" 2>&1; python3 G_run.py check "specs/$1.json" "out/$1.jsonl" > "logs/$1.check"; st "$1 完成:$(cat "logs/$1.check")"; }
st "开发段启动"
occ G_tune1; run G_tune1
python3 G_summ.py select1; st "第一段选完,第二段的 spec 已生成"
occ G_tune2; run G_tune2
python3 G_summ.py select2; st "选参完成"
occ G_confirm; run G_confirm
python3 G_checks.py ref specs/REF_frozen_confirm.json out/REF_frozen_confirm.jsonl 8 >> logs/REF_frozen_confirm.log 2>&1; st "确认段的冻结代码参照跑完"
python3 G_checks.py confirm > logs/dev_5_confirm.txt; st "$(tail -1 logs/dev_5_confirm.txt)"
python3 G_summ.py adopt
st "开发段全部完成;下一步:填附录、第二次冻结(python3 G_run.py manifest 给出机器可读行)"
