"""sim_v2/provenance.py —— 代码版本与种子保护(审查 M5)。

- code_manifest():sim_v2 全部 .py + frozen/ 的 .py/.json + assets/*.json 的 sha1 清单,与总 sha1 前 12 位(code_sha)。
- seed_guard(seed):instance.make 每次生成实例前调用,任何入口(run.py、tools/、exact.py、临时脚本)都绕不过:
  * 81000～81999(正式测试段)必须同时满足:
      环境变量 DWS_FORMAL_PREREG=预注册文件路径,DWS_FORMAL_SPEC=本次 spec 路径;
      预注册文件的 sha1 = 同名 .sha1 文件里写的值;
      预注册文件里写有一行 “code_sha: <12 位>”,等于当前 code_manifest();
      预注册里可以有多行 “spec_sha1: <40 位> <spec 文件名>”(一份预注册核多个 spec,按文件名一一对应),
      本次 spec 的文件名必须在其中、且 sha1 与该行相同;同一文件名出现两次即报错;
      FORMAL_LOCK.txt 锁住预注册本身:第一次正式运行时写入预注册 sha1;之后任何正式运行的预注册 sha1 必须相同
      (换预注册须人工改锁文件,留痕)。同一份预注册下的各个 spec 可以分批跑,锁不限制 spec;
    每次生成正式实例都往 formal_runs.log 追加一行(时间、用户、主机、进程、spec 名、种子、code_sha、预注册 sha1)。
  * 80000～80999(前期结果段)只许回归:环境变量 DWS_REGRESS_REF=1(run.py 在 purpose=regress_ref 时设置)。
限制(写明):文件系统权限之外,有心人仍可同时改代码、预注册与锁文件;这里能做到的是“不会误跑、改了会留痕”。"""
from __future__ import annotations

import getpass
import glob
import hashlib
import json
import os
import platform
import re
import time

HERE = os.path.dirname(os.path.abspath(__file__))
_OK = {}


def original_digest(path, algo):
    """公开版专用:本文件若是只改过注释、字符串或路径的公开副本(登记在 ../PUBLIC_EDITS.json),返回原件的校验码;否则返回文件自己的。
    公开副本再有任何改动,校验码就对不上登记值,返回的是实际值,核对照样报错。"""
    h = hashlib.new(algo, open(path, "rb").read()).hexdigest()
    reg = os.path.join(HERE, "..", "PUBLIC_EDITS.json")
    if "edits" not in _OK:
        _OK["edits"] = json.load(open(reg, encoding="utf-8")) if os.path.exists(reg) else {}
    e = _OK["edits"].get(os.path.relpath(os.path.abspath(path), os.path.abspath(os.path.join(HERE, ".."))).replace(os.sep, "/"))
    return e["original_" + algo] if e and e["public_" + algo] == h else h


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def code_manifest():
    files = sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "frozen", "*.py"))
                   + glob.glob(os.path.join(HERE, "frozen", "*.json")) + glob.glob(os.path.join(HERE, "assets", "*.json")))
    man = {os.path.relpath(f, HERE): original_digest(f, "sha1") for f in files}
    return hashlib.sha1(canon(man).encode()).hexdigest()[:12], man


def sha1_file(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


def parse_prereg(txt):
    """从预注册正文取 code_sha 与 {spec 文件名: sha1}。格式错、重名都报错。"""
    cs = re.findall(r"^code_sha:\s*([0-9a-f]{12})\s*$", txt, flags=re.M)
    assert len(cs) == 1, f"预注册里须恰好一行 code_sha:(找到 {len(cs)} 行)"
    specs = {}
    for sha, name in re.findall(r"^spec_sha1:\s*([0-9a-f]{40})\s+(\S+\.json)\s*$", txt, flags=re.M):
        assert name not in specs, f"预注册里 spec {name} 出现两次"
        specs[name] = sha
    assert specs, "预注册里没有 “spec_sha1: <40 位> <文件名>” 行"
    return cs[0], specs


def formal_check(pr, sp, lock_write=True):
    """核对:预注册 sha1 = 同名 .sha1;code_sha 相同;spec 文件名在清单里且 sha1 相同;锁文件。返回 (预注册 sha1, code_sha, spec 名)。
    lock_write=False 只核不写锁(冻结前自检用)。"""
    psha = sha1_file(pr)
    shaf = pr.rsplit(".", 1)[0] + ".sha1"
    assert os.path.exists(shaf) and open(shaf).read().split()[0] == psha, "预注册文件与其 .sha1 不符"
    want_cs, specs = parse_prereg(open(pr, encoding="utf-8").read())
    cs = code_manifest()[0]
    assert cs == want_cs, f"当前代码 {cs} 与预注册冻结的 {want_cs} 不符"
    name = os.path.basename(sp)
    assert name in specs, f"spec {name} 不在预注册清单里"
    assert sha1_file(sp) == specs[name], f"spec {name} 的 sha1 与预注册不符"
    lock = os.path.join(HERE, "FORMAL_LOCK.txt")
    if os.path.exists(lock):
        assert open(lock).read().split()[0] == psha, "预注册 sha1 与 FORMAL_LOCK.txt 记录的不同(换预注册须人工改锁文件)"
    elif lock_write:
        open(lock, "w").write(f"{psha} {pr} {time.strftime('%F %T')}\n")
    return psha, cs, name


def _formal_check():
    if "formal" in _OK:
        return _OK["formal"]
    pr, sp = os.environ.get("DWS_FORMAL_PREREG"), os.environ.get("DWS_FORMAL_SPEC")
    assert pr and sp, "81000 段是正式测试段:须设 DWS_FORMAL_PREREG 与 DWS_FORMAL_SPEC(run.py / exact_run.py --formal 会设)"
    _OK["formal"] = formal_check(pr, sp)
    return _OK["formal"]


def seed_guard(seed):
    seed = int(seed)
    if 81000 <= seed < 82000:
        psha, cs, name = _formal_check()
        with open(os.path.join(HERE, "formal_runs.log"), "a") as f:
            f.write(f"{time.strftime('%F %T')} {getpass.getuser()}@{platform.node()} pid{os.getpid()} spec{name} seed{seed} code{cs} prereg{psha[:12]}\n")
    elif 80000 <= seed < 81000:
        assert os.environ.get("DWS_REGRESS_REF") == "1", f"种子 {seed} 属前期结果段:只许回归(run.py purpose=regress_ref)"


def relock(prereg, reason):
    """手工换锁(偏离规则第 9.1 节第 5 条):把 FORMAL_LOCK.txt 换成新预注册的 sha1,并往 FORMAL_LOCK_log.txt 追加一行(时间、旧值、新值、原因)。
    用法:python provenance.py relock 新预注册.md "原因"。"""
    lock = os.path.join(HERE, "FORMAL_LOCK.txt")
    old = open(lock).read().split()[0] if os.path.exists(lock) else "(无)"
    new = sha1_file(prereg)
    with open(os.path.join(HERE, "FORMAL_LOCK_log.txt"), "a") as f:
        f.write(f"{time.strftime('%F %T')} {getpass.getuser()}@{platform.node()} 旧 {old} → 新 {new} {prereg} 原因:{reason}\n")
    open(lock, "w").write(f"{new} {prereg} {time.strftime('%F %T')}\n")
    return old, new


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == "relock":
        print(relock(sys.argv[2], sys.argv[3]))
    else:
        print(code_manifest()[0])
