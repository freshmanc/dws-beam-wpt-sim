"""能效等数字的独立核对（只读原始 jsonl、冻结代码常数；不调用 figs/ 下任何脚本）。

每一项都从原始数据或源文件重算；判定逻辑见各项 ok=... 表达式。
"""
import sys, os, re, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

HERE = os.path.dirname(__file__)
PAPER = os.path.abspath(os.path.join(HERE, '..'))
R = Rec()


def tex(name):
    return open(os.path.join(PAPER, name), encoding='utf-8').read()





# ---------------- 冻结代码常数（按文本解析，不 import） ----------------
SIMSRC = open(os.path.join(ROOT, 'code', 'sim_v2', 'frozen', 'sim.py'), encoding='utf-8').read()
def const(name):
    return float(eval(re.search(r'^%s\s*=\s*([^#\n]+)' % name, SIMSRC, re.M).group(1), {}))
P_TX, G_TX, G_RX, FREQ, H_TX, H_RX, RHO_SW = [const(k) for k in ('P_TX', 'G_TX', 'G_RX', 'FREQ', 'H_TX', 'H_RX', 'RHO_SW')]
INSTSRC = open(os.path.join(ROOT, 'code', 'sim_v2', 'instance.py'), encoding='utf-8').read()
Q, SCAN = [float(x) for x in re.search(r'^Q, SCAN, SPEED, ST_MULT, TAKT, JIT = ([0-9.]+), ([0-9.]+),', INSTSRC, re.M).groups()]
CFGSRC = open(os.path.join(ROOT, 'code', 'sim_v2', 'config.py'), encoding='utf-8').read()
eta_max, p_half, slope = [float(x) for x in re.search(r'"xiaoA": dict\(eta_max=([0-9.]+), p_half_dbm=([-0-9.]+), s=([0-9.]+)', CFGSRC).groups()]

# ---------------- 原始数据 ----------------
fast = [r for r in load('M1_fast') if r['label'] == 'A']
slow = [r for r in load('M1_slow') if r['label'] == 'A']
abl = [r for r in load('M1_abl') if r['label'] == 'A']
CELLS = [(9, 0.9), (9, 1.0), (9, 1.1), (9, 1.2), (16, 0.9), (16, 1.0), (16, 1.1), (16, 1.2)]
B12 = ['greedy', 'greedy_pred', 'soc0', 'soc02', 'xu_all', 'haste_h1', 'haste_fn1', 'sawada_rr', 'sawada_mm', 'sawada_mmw', 'fluid', 'fluid_rs']

# e_deliv 含义核对：world.py 中只在 t < T_score 累加 sum(e_in)（整流后、存入前）
W = open(os.path.join(ROOT, 'code', 'sim_v2', 'world.py'), encoding='utf-8').read()
ok_def = ('if t < ctx.T_score:' in W and 'self.e_deliv += float(np.sum(e_in))' in W
          and W.index('if t < ctx.T_score:') < W.index('self.e_deliv += float(np.sum(e_in))'))
R.add('VII-A', 'e_deliv 定义：计分窗内整流后送达能量（含满充浪费）', 'sec7 能效段', '计分小时内送达能量、含满充浪费',
      '是' if ok_def else '否', 'code/sim_v2/world.py step()', ok=ok_def)
# off_frac 定义
ok_off = 'off_frac=float(1 - inst.avail[:, :T_score].mean())' in INSTSRC
R.add('VII-A', 'off_frac = 1 − 计分窗内平均可用率', 'sec7 能效段', '可用发射机秒数', '是' if ok_off else '否', 'code/sim_v2/instance.py', ok=ok_off)

# 每 (N,ρ,seed) 的 E_tx
def etx(r):
    return P_TX * r['N'] * r['T_score'] * r['cfg']['dt'] * (1 - r['info']['off_frac'])

per = {}
for r in fast + slow:
    for m in r['J']:
        mm = r['m'].get(m)
        if not mm or 'e_deliv' not in mm:
            continue
        U = np.asarray(r['U'][m])
        per.setdefault((r['N'], r['rho_net'], m), []).append(
            (mm['e_deliv'] / etx(r), U.sum() * r['T_score'] / (etx(r) / 1e3), U.max(), etx(r)))
M14 = ['pdws', 'dws0'] + B12
eta = {(N, rho, m): np.mean([x[0] for x in per[(N, rho, m)]]) for N, rho in CELLS for m in M14}
opk = {(N, rho, m): np.mean([x[1] for x in per[(N, rho, m)]]) for N, rho in CELLS for m in M14}
umax = {(N, rho, m): np.mean([x[2] for x in per[(N, rho, m)]]) for N, rho in CELLS for m in M14}
n_ok = all(len(per[(N, rho, m)]) == 40 for N, rho in CELLS for m in M14)
R.add('VII-A', '能效计算每格每方法 40 种子', '—', '40', '40' if n_ok else '不足', 'raw/M1_fast+M1_slow', ok=n_ok)

Etx_all = [x[3] for v in per.values() for x in v]
s_etx = f'{f(min(Etx_all)/1e3,0)}--{f(max(Etx_all)/1e3,0)}'
R.add('VII-A', '发射能量上界 kJ/运行', 'sec7 能效段', '759--1843', s_etx, 'P_TX·N·T_s·(1−off_frac)',
      ok=(s_etx == '759--1843'))
e_all = [eta[k] for k in eta]
s_all = f'{f(100*min(e_all),3)}--{f(100*max(e_all),3)}'
R.add('VII-A', '14 方法送达/发射比 %', 'sec7 能效段', '0.025--0.034', s_all, 'raw e_deliv / E_tx',
      ok=(s_all == '0.025--0.034'))
e_p = [eta[(N, rho, 'pdws')] for N, rho in CELLS]
s_p = f'{f(100*min(e_p),3)}--{f(100*max(e_p),3)}'
R.add('VII-A', 'P-DWS 送达/发射比 %', 'sec7 能效段', '0.031--0.033', s_p, 'raw', ok=(s_p == '0.031--0.033'))
ratio = [eta[(N, rho, 'pdws')] / max(eta[(N, rho, m)] for m in B12) for N, rho in CELLS]
s_ratio = f'{f(min(ratio),3)}--{f(max(ratio),3)}'
R.add('VII-A', 'P-DWS 效率 / 12 方法最好', 'sec7 能效段', '0.925--1.008', s_ratio, 'raw', ok=(s_ratio == '0.925--1.008'))
low_all = [(N, rho) for N, rho in CELLS if all(opk[(N, rho, 'pdws')] < opk[(N, rho, m)] for m in B12)]
not_low = [c for c in CELLS if c not in low_all]
beat = {c: sorted(m for m in B12 if opk[(c[0], c[1], m)] <= opk[(c[0], c[1], 'pdws')]) for c in not_low}
ok_beat = (len(low_all) == 7 and not_low == [(16, 1.2)] and beat[(16, 1.2)] == sorted(['haste_h1', 'xu_all', 'soc02'])
           and all(umax[(16, 1.2, m)] > umax[(16, 1.2, 'pdws')] for m in beat[(16, 1.2)]))
R.add('VII-A', '每 kJ 断电秒数：7/8 格低于全部 12 方法；N16ρ1.2 被 HASTE H1、TUSA、SoC-0.2 超过且它们最大断电更高', 'sec7 能效段',
      '7 格；HASTE(H=1)/TUSA/SoC-0.2', f'{len(low_all)} 格；例外 {not_low} 被 {beat}；Umax 更高 {[umax[(16,1.2,m)] > umax[(16,1.2,"pdws")] for m in beat.get((16,1.2),[])]}',
      'raw U、E_tx', ok=ok_beat)

# ---------------- untuned 臂 ----------------
def cellmean(rows, m, N, rho):
    return float(np.mean([r['J'][m] for r in rows if r['N'] == N and r['rho_net'] == rho and m in r['J']]))
ju = {c: cellmean(abl, 's1_untuned', *c) for c in CELLS}
jp = {c: cellmean(fast, 'pdws', *c) for c in CELLS}
nb = {c: sum(cellmean(slow if m in ('greedy_pred', 'haste_fn1') else fast, m, *c) < ju[c] for m in B12) for c in CELLS}
s_ju = f'{f(min(ju.values()),3)}--{f(max(ju.values()),3)}'
R.add('VII-B', 'untuned 臂均值 J 范围', 'sec7 消融段', '0.226--0.397', s_ju, 'raw/M1_abl s1_untuned', ok=(s_ju == '0.226--0.397'))
dd = [ju[c] - jp[c] for c in CELLS]
s_dd = f'{f(min(dd),3)}--{f(max(dd),3)}'
R.add('VII-B', 'untuned 臂比 P-DWS 高', 'sec7 消融段', '0.206--0.255', s_dd, 'raw', ok=(s_dd == '0.206--0.255'))
ok_nb = min(nb.values()) >= 10 and all(nb[c] == 12 for c in CELLS if c[0] == 9)
R.add('VII-B', '每格至少 10/12 方法优于 untuned；N=9 全部 12', 'sec7 消融段；摘要', '≥10；N9 全 12', str({cellkey(*c): v for c, v in nb.items()}), 'raw',
      ok=ok_nb)
# 表 III 描述行（解析 tex 与原始数据比对）
tab = tex('figs/tab_ablation.tex')
def row(label):
    line = [l for l in tab.split('\n') if l.startswith(label)][0]
    return [c.strip().replace('$-$', '-').replace('\\\\', '').strip() for c in line.split('&')[1:]]
rc = {c: cellmean(abl, 'rec_clip', *c) - jp[c] for c in CELLS}
def sd(x):
    s = '%+.4f' % x
    return '0.0000' if s in ('+0.0000', '-0.0000') else s
ok_rows = row('One-sided, zero target') == [sd(ju[c] - jp[c]) for c in CELLS] and row('Two-sided, physical storage') == [sd(rc[c]) for c in CELLS]
R.add('表III', '两行描述臂 d̄ = J(臂) − J(P-DWS)', 'figs/tab_ablation.tex', ' / '.join(row('One-sided, zero target')), ' / '.join(sd(ju[c] - jp[c]) for c in CELLS), 'raw/M1_abl', ok=ok_rows)
# P-DWS J 范围（定理段引用）
s_pj = f'{f(min(jp.values()),3)}--{f(max(jp.values()),3)}'
R.add('V-D', 'P-DWS 表 II 中 J 范围', 'sec5 推论后', '0.020--0.185', s_pj, 'raw/M1_fast', ok=(s_pj == '0.020--0.185'))
rs = f'{RHO_SW:.3f}'
R.add('V-D', 'ρ_sw=1/12≈0.083', 'sec5 推论后', '0.083', rs, 'frozen/sim.py RHO_SW', ok=(rs == '0.083'))

# ---------------- 表 II 来源标注 ----------------
tm = tex('figs/tab_main.tex')
exp_origin = {'Greedy': 'C', 'Greedy-P': 'C', 'SoC-0': 'C', 'SoC-0.2': 'C', 'TUSA': 'L', 'HASTE ($H{=}1$\\,s)': 'L', 'HASTE ($H{=}60$\\,s)': 'L',
              'Group-RR': 'I', 'Group-MM': 'I', 'Group-MMW': 'I', 'Fluid': 'C', 'Fluid-RS': 'C'}
got = {}
for l in tm.split('\n'):
    m = re.match(r'^(.*?)\$\^\{\\mathrm\{([LIC])\}\}\$ &', l)
    if m:
        got[m.group(1)] = m.group(2)
R.add('表II', '12 方法来源标注 L/I/C', 'figs/tab_main.tex', str(got), str(exp_origin), 'supp 基线表与 sec6 的来源描述', ok=(got == exp_origin))

# ---------------- 实际供需比 ----------------
rr = {c: np.mean([r['info']['agg']['D_over_Sav'] for r in fast if r['N'] == c[0] and r['rho_net'] == c[1]]) for c in CELLS}
raw_ex = [100 * (rr[c] / c[1] - 1) for c in CELLS]
p3 = [100 * (round(rr[c], 3) / c[1] - 1) for c in CELLS]
s_p3 = f'{min(p3):.1f}--{max(p3):.1f}'
ok_rr = s_p3 == '1.2--1.5' and 1.2 <= min(raw_ex) and max(raw_ex) <= 1.5
R.add('VI-A', '实际供需比高出名义 %（按正文 8 个三位小数值）', 'sec6:4', '1.2--1.5', f'{s_p3}（原始精度 {min(raw_ex):.2f}--{max(raw_ex):.2f}）', 'raw info.agg.D_over_Sav', ok=ok_rr)


# ---------------- 整流曲线、链路 ----------------
etaf = lambda dbm: eta_max / (1 + np.exp(-slope * (dbm - p_half)))
def p_rf(th):
    d = (H_TX - H_RX) / np.cos(np.radians(th))
    return P_TX * G_TX * G_RX * ((3e8 / FREQ) / (4 * np.pi * d)) ** 2 * np.cos(np.radians(th)) ** Q
dbm = lambda w: 10 * np.log10(w * 1e3)
s1 = f'{f(100*etaf(-10),0)}/{f(100*etaf(-20),0)}'
R.add('III-C', '外推区效率 −10/−20 dBm (%)', 'sec3 整流段', '15/4', s1, 'config.py xiaoA 参数', ok=(s1 == '15/4'))
s2 = f'{f(dbm(p_rf(SCAN)),1)}--{f(dbm(p_rf(0)),1)}'
R.add('III-C', '目标链路射频功率 dBm（扫描范围）', 'sec3 整流段', '7.3--13.3', s2, 'frozen/sim.py + instance.py Q、SCAN', ok=(s2 == '7.3--13.3'))
s3 = f'{f(H_TX-H_RX,1)}--{f((H_TX-H_RX)/np.cos(np.radians(SCAN)),1)}'
R.add('VIII', '链路距离 m', 'sec8 局限', '3.6--5.1', s3, 'H_TX−H_RX、SCAN', ok=(s3 == '3.6--5.1'))

# ---------------- 重入能量 ----------------
lm = [np.mean([r['info']['load_mW_scaled'] for r in fast if r['N'] == c[0] and r['rho_net'] == c[1]]) for c in CELLS]
s4 = f'{f(300*min(lm)/1e3,1)}--{f(300*max(lm)/1e3,1)}'
R.add('VII-C', '重入能量 300 s × 平均负载 (J)', 'sec7 重入段', '1.1--1.6', s4, 'raw info.load_mW_scaled', ok=(s4 == '1.1--1.6'))
s5 = f'{f(33/25,1)}--{f(78/25,1)}'
R.add('VII-C', 'Bae 2020：25 节点合计 33–78 J → 每节点', 'sec7 重入段', '1.3--3.1', s5, '参数出处与TGCN要求_v1.md 第 2 节（文献值）', ok=(s5 == '1.3--3.1'))

# ---------------- 储能项 C/(dT) ----------------
s6 = f'{2400/3600:.2f}'
R.add('VII-E', '最大 C/(dT)', 'sec7 储能段', '0.67', s6, 'C/ℓ=2400 s, T=3600 s', ok=(s6 == '0.67'))

# ---------------- 调参预算 ----------------
untuned_methods = [m for m in B12 if m not in ('xu_all', 'fluid', 'fluid_rs')]
R.add('VI-B', '其余未调方法个数', 'sec6 调参段', '9', str(len(untuned_methods)), 'B12 减去三个强对照', ok=(len(untuned_methods) == 9))

idm = {}
for r in fast + slow:
    for m in r['J']:
        mm = r['m'].get(m)
        if mm and m in M14:
            idm.setdefault(m, []).append((mm['ep50_mean'], mm['longest50_s_max'], mm['lost50_mean']))
idv = {m: np.mean(v, axis=0) for m, v in idm.items()}
ok_id = (all(len(idm[m]) == 320 for m in M14) and all(idv['pdws'][0] < idv[m][0] and idv['pdws'][2] < idv[m][2] for m in B12)
         and all(idv['pdws'][1] < idv[m][1] for m in M14 if m != 'pdws') and idv['dws0'][0] < idv['pdws'][0] and idv['dws0'][2] < idv['pdws'][2]
         and f(idv['dws0'][0], 1) == '9.1' and f(idv['pdws'][0], 1) == '10.8')
R.add('补充', '理想节点：P-DWS 段数/丢样少于 12 方法、最长断电 14 方法最短；变体段数 9.1 vs 10.8、丢样更少', 'supp 结果节', '是',
      f'P {idv["pdws"].round(2).tolist()} 变体 {idv["dws0"].round(2).tolist()}', 'raw/M1_fast+M1_slow m 字段', ok=ok_id)
tid = tex('supp/figs/tab_s_ideal_desc.tex')
ok_tab = all(('%.4f' % np.mean([r['J'][m] for r in fast + slow if m in r['J'] and r['m'].get(m)])) in tid for m in M14)
R.add('补充', '理想节点表 mean J 列与原始数据一致', 'supp/figs/tab_s_ideal_desc.tex', '14 行', '一致' if ok_tab else '不一致', 'raw', ok=ok_tab)


R.dump(os.path.join(HERE, 'a8_out.json'))
bad = [i for i in R.items if not i['ok']]
print('核对', len(R.items), '项；不一致', len(bad))
