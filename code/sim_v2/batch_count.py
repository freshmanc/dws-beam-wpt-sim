"""sim_v2/batch_count.py —— 批间核查计数(不输出任何 J 或方法成绩,揭盲前可用)。

用法:python batch_count.py OUT1.jsonl [OUT2.jsonl …]
对每个文件报:行数;(行 × 方法)条目数;出错数(不含超时)、超时数、实例生成出错数;
consist 异常数(不含 dt≥2 的“记录”)与 dt≥2 记录数;P-DWS 族命题 2 逐路径检查的违例运行数、viol/viol_phys 合计、dth_max 最大、maxZ/boundZ 最大;
能量守恒残差的最大值;以及停止条件(出错含超时 >1% 或任何 consist 异常)是否触发。"""
import json
import sys

from policies import guarantee_bad


def count(path):
    n = ent = err = tout = ierr = cbad = crec = 0
    g_bad = g_runs = viol = violp = 0
    dth = zr = eb = 0.0
    for l in open(path):
        if not l.strip():
            continue
        d = json.loads(l)
        n += 1
        ent += len(d.get("methods", []))
        for m, v in d.get("err", {}).items():
            if m == "inst":
                ierr += 1
            elif v == "timeout":
                tout += 1
            else:
                err += 1
        for m, v in d.get("consist", {}).items():
            if v == "ok":
                continue
            if str(v).startswith("记录(dt≥2)"):
                crec += 1
            else:
                cbad += 1
        for m, z in d.get("diag", {}).items():
            if not z:
                continue
            g_runs += 1
            g_bad += int(guarantee_bad(z, mono=(z.get("theta") == "mono")))
            viol += int(z.get("viol", 0)); violp += int(z.get("viol_phys", 0))
            dth = max(dth, float(z.get("dth_max", 0.0)))
            if z.get("boundZ"):
                zr = max(zr, float(z["maxZ"]) / float(z["boundZ"]))
        for m, mm in d.get("m", {}).items():
            eb = max(eb, float(mm.get("ebal_resid", 0.0) or 0.0))
    stop = (ent > 0 and (err + tout) / ent > 0.01) or cbad > 0
    return dict(file=path, rows=n, entries=ent, err=err, timeout=tout, inst_err=ierr, consist_bad=cbad, consist_dt2_record=crec,
                p2_runs=g_runs, p2_bad_runs=g_bad, viol_sum=viol, viol_phys_sum=violp, dth_max=dth, maxZ_over_bound=zr,
                ebal_resid_max=eb, stop=stop)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(count(p), ensure_ascii=False))
