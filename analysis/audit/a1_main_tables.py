"""表 III（主结果）、表 IV 上下半、表 V、VII-A/B/C/D 前半散数的独立重算。"""
import sys, re, os, collections, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

R = Rec()
T = tests_by_id()
HERE = os.path.dirname(__file__)
PAPER = os.path.join(HERE, '..')

CELLS = [(9, 0.9), (9, 1.0), (9, 1.1), (9, 1.2), (16, 0.9), (16, 1.0), (16, 1.1), (16, 1.2)]
EXT = ['greedy', 'greedy_pred', 'soc0', 'soc02', 'xu_all', 'haste_h1', 'haste_fn1',
       'sawada_rr', 'sawada_mm', 'sawada_mmw', 'fluid', 'fluid_rs']
NAME = dict(greedy='Greedy', greedy_pred='Greedy-P', soc0='SoC-0', soc02='SoC-0.2', xu_all='TUSA',
            haste_h1='HASTE ($H{=}1$\\,s)', haste_fn1='HASTE ($H{=}60$\\,s)', sawada_rr='Group-RR',
            sawada_mm='Group-MM', sawada_mmw='Group-MMW', fluid='Fluid', fluid_rs='Fluid-RS')
TIERSYM = {'胜': '$\\bullet$', '小胜': '$\\circ$', '测不出差别': '--', '小输': '$\\triangle$', '输': '$\\blacktriangle$'}

# ---------- 读表 III 原文 ----------
tab = open(os.path.join(PAPER, 'figs', 'tab_main.tex')).read()
rows_tex = {}
for line in tab.splitlines():
    if '&' in line and '\\\\' in line:
        cells = [c.strip() for c in line.replace('\\\\', '').split('&')]
        name = re.sub(r'\$\^\{\\mathrm\{[LIC]\}\}\$', '', cells[0])
        rows_tex[name.replace('\\textbf{', '').rstrip('}')] = cells[1:]

fast = load('M1_fast'); slow = load('M1_slow')
J = collections.defaultdict(dict)  # (N,rho) -> method -> {seed: J}
for r in fast + slow:
    for m, v in r['J'].items():
        J[(r['N'], r['rho_net'])].setdefault(m, {})[r['seed']] = v

def arr(c, m):
    d = J[c][m]; ks = sorted(d)
    return np.array([d[k] for k in ks]), ks

# 表 III 各格均值与档位
for j, c in enumerate(CELLS):
    jp, ks = arr(c, 'pdws')
    assert len(ks) == 40
    val = f(jp.mean(), 4)
    R.add('表III', f'P-DWS 均值 {c}', 'figs/tab_main.tex', rows_tex['P-DWS'][j].replace('\\textbf{', '').rstrip('}'), val, 'raw/M1_fast')
    for m in EXT:
        jo, ks2 = arr(c, m)
        assert ks2 == ks, (m, c)
        t = T[('FM1', f'pdws>{m}|{cellkey(*c)}')]
        paper = rows_tex[NAME[m]][j]
        mine = f'{f(jo.mean(), 4)}\\,{TIERSYM[t["tier"]]}'
        R.add('表III', f'{NAME[m]} {c}', 'figs/tab_main.tex', paper, mine, 'raw/M1_fast|M1_slow + 检 FM1 档位')
        # 交叉核对 json 的 mean d 与 R
        dm, r = d_r(jo, jp)
        if abs(dm - t['mean']) > 1e-12 or abs(r - t['R'] / (1 + t['R'])) > 1e-9:
            print('   !! 检验汇总 mean/R 与原始数据不符', m, c, dm, t['mean'], r, t['R'])

# 底三行：最强基线、d、r
best = {}
for j, c in enumerate(CELLS):
    jp, _ = arr(c, 'pdws')
    means = {m: arr(c, m)[0].mean() for m in EXT}
    b = min(means, key=means.get); best[c] = b
    jo, _ = arr(c, b)
    dm, r = d_r(jo, jp)
    R.add('表III', f'最强基线 {c}', 'figs/tab_main.tex', rows_tex[[k for k in rows_tex if k.replace('\\makecell[l]{', '').startswith('Strongest')][0]][j], NAME[b].split(' ')[0] if b.startswith('haste') else NAME[b], 'raw')
    R.add('表III', f'd vs 最强 {c}', 'figs/tab_main.tex', rows_tex[r'$\bar d$ vs strongest'][j], f(dm, 4), 'raw')
    R.add('表III', f'r vs 最强 {c}', 'figs/tab_main.tex', rows_tex['$r$ vs strongest'][j], pct(r) + '\\%', 'raw, r=1-ΣJP/ΣJc')
    best[c] = (b, dm, r)

hi = [c for c in CELLS if c[1] >= 1.0]
rs = [best[c][2] for c in hi]; ds = [best[c][1] for c in hi]
rng_r = f'{pct(min(rs))}--{pct(max(rs))}'
R.add('VII-A', 'r 范围(ρ≥1.0 六格)', 'sec7:6', '20.0--40.4', rng_r, 'raw')
R.add('VII-A', 'd 范围(ρ≥1.0 六格)', 'sec7:6', '0.026--0.053', f'{f(min(ds),3)}--{f(max(ds),3)}', 'raw')
cmin_r = min(hi, key=lambda c: best[c][2]); cmin_d = min(hi, key=lambda c: best[c][1])
R.add('VII-A', '最小 r 所在格/基线/d', 'sec7:6', '20.0% Fluid-RS N16 ρ1.2 d=0.0462',
      f'{pct(best[cmin_r][2])}% {NAME[best[cmin_r][0]]} N{cmin_r[0]} ρ{cmin_r[1]} d={f(best[cmin_r][1],4)}', 'raw')
R.add('VII-A', '最小 d 所在格/基线/r', 'sec7:6', '0.0264 SoC-0.2 N9 ρ1.0 r=40.3%',
      f'{f(best[cmin_d][1],4)} {NAME[best[cmin_d][0]]} N{cmin_d[0]} ρ{cmin_d[1]} r={pct(best[cmin_d][2])}%', 'raw')

# 72/72、全体显著
def tiers(fam, pred):
    return collections.Counter(t['tier'] for (fa, i), t in T.items() if fa == fam and pred(i, t))
def sigall(fam, pred):
    return sum(t['sig_all'] for (fa, i), t in T.items() if fa == fam and pred(i, t))
def rho_of(i):
    m = re.search(r'ρ([\d.]+)', i); return float(m.group(1))
ext_pred = lambda i, t: i.split('|')[0].split('>')[1] in EXT and rho_of(i) >= 1.0
c = tiers('FM1', ext_pred); s = sigall('FM1', ext_pred)
R.add('VII-A', '72/72 胜且全体显著', 'sec7:6', '72 胜(共72), 72 全体显著', f'{c.get("胜",0)} 胜(共{sum(c.values())}), {s} 全体显著', '检 FM1')
p09 = lambda i, t: i.split('|')[0].split('>')[1] in EXT and rho_of(i) == 0.9
R.add('VII-A', 'ρ0.9 胜数', 'sec7:8', '22/24', f'{tiers("FM1", p09).get("胜",0)}/{sum(tiers("FM1", p09).values())}', '检 FM1')
t1 = T[('FM1', 'pdws>greedy|N9ρ0.9')]; t2 = T[('FM1', 'pdws>greedy_pred|N9ρ0.9')]
R.add('VII-A', 'N9ρ0.9 vs Greedy', 'sec7:8', '测不出差别 d=0.0040', f'{t1["tier"]} d={f(np.mean(arr((9,0.9),"greedy")[0]-arr((9,0.9),"pdws")[0]),4)}', 'raw+检')
R.add('VII-A', 'N9ρ0.9 vs Greedy-P', 'sec7:8', '小胜 d=0.0036', f'{t2["tier"]} d={f(np.mean(arr((9,0.9),"greedy_pred")[0]-arr((9,0.9),"pdws")[0]),4)}', 'raw+检')

# 线性 68/68
lin_pred = lambda i, t: i.split('|')[0].split('>')[1] in EXT and rho_of(i) >= 1.0 and i.startswith('pdws>')
c = tiers('FM1L', lin_pred); s = sigall('FM1L', lin_pred)
R.add('VII-A', '线性整流 68/68 胜', 'sec7:8', '68 胜/68（全体显著 68）', f'{c.get("胜",0)} 胜/{sum(c.values())}（全体显著 {s}）', '检 FM1L')
ml_slow = load('M1L_slow')
R.add('VII-A', '线性慢基线种子数与格', 'sec7:8', '20 seeds, ρ∈[1.0, 1.2]',
      f'{len(set(r["seed"] for r in ml_slow))} seeds, ρ∈{sorted(set(r["rho_net"] for r in ml_slow))}', 'raw/M1L_slow')

# ---------- 变体（backlog） ----------
vt = {c: T[('FM1', f'pdws>dws0|{cellkey(*c)}')] for c in CELLS}
cnt = collections.Counter(t['tier'] for t in vt.values())
R.add('摘要/VII-B', '对变体档位计数', 'sec_abstract:1; sec7:24', '小输3/小胜2/测不出3', f'小输{cnt["小输"]}/小胜{cnt["小胜"]}/测不出{cnt["测不出差别"]}', '检 FM1')
dd = {}
for c in CELLS:
    jo, _ = arr(c, 'dws0'); jp, _ = arr(c, 'pdws'); dd[c] = d_r(jo, jp)
mx = max(abs(v[0]) for v in dd.values())
R.add('摘要/结论/VII-B', '对变体 |d| 最大（百分点）', 'sec_abstract:1; sec9:3; sec7:24', '<0.4 pp', f'{f(100*mx,3)} pp', 'raw', ok=100 * mx < 0.4)
for c, pd_, pr in [((9, 0.9), '0.0008', '4.3'), ((9, 1.0), '0.0017', '4.6'), ((16, 0.9), '0.0016', '5.2'),
                   ((9, 1.2), '0.0030', '2.0'), ((16, 1.2), '0.0039', '2.1')]:
    R.add('VII-B', f'对变体 {c} |d| 与 %', 'sec7:24', f'{pd_}, {pr}%', f'{f(abs(dd[c][0]),4)}, {pct(abs(dd[c][1]))}%', 'raw, r=1-ΣJP/ΣJc')
R.add('VII-B', '全体校正后仍显著：N16ρ0.9 小输与两小胜', 'sec7:24', '是/是/是（另：N9ρ0.9 False, N9ρ1 False）',
      '/'.join('是' if vt[c]['sig_all'] else '否' for c in [(16, 0.9), (9, 1.2), (16, 1.2)]) +
      f'（另：N9ρ0.9 {vt[(9,0.9)]["sig_all"]}, N9ρ1 {vt[(9,1.0)]["sig_all"]}）', '检 FM1 sig_all')
fe = [T[('FE1', f'pdws≈dws0|{cellkey(*c)}')] for c in CELLS]
R.add('VII-B', 'TOST 8/8 通过', 'sec7:24', '8/8（其中全体校正下仍通过 7）', f'{sum(t["tier"]=="等价" for t in fe)}/8（其中全体校正下仍通过 {sum(t["sig_all"] for t in fe)}）', '检 FE1')
cl = collections.Counter(T[('FM1L', f'pdws>dws0|{cellkey(*c)}')]['tier'] for c in CELLS)
R.add('VII-B', '线性整流对变体 1/2/5', 'sec7:24', '小输1/小胜2/测不出5', f'小输{cl["小输"]}/小胜{cl["小胜"]}/测不出{cl["测不出差别"]}', '检 FM1L')
c2 = collections.Counter(T[('FM2', f'pdws>dws0|{cellkey(*c)}')]['tier'] for c in CELLS)
R.add('VII-B/VII-D', '门槛节点对变体 3/2/3', 'sec7:24; sec7:43', '小输3/小胜2/测不出3', f'小输{c2["小输"]}/小胜{c2["小胜"]}/测不出{c2["测不出差别"]}', '检 FM2')

# ---------- 表 IV 上半 ----------
abl = load('M1_abl')
A = collections.defaultdict(dict)
for r in abl + fast:
    for m, v in r['J'].items():
        A[(r['N'], r['rho_net'])].setdefault(m, {})[r['seed']] = v
def aarr(c, m):
    d = A[c][m]; ks = sorted(d); return np.array([d[k] for k in ks])
tab4 = open(os.path.join(PAPER, 'figs', 'tab_ablation.tex')).read()
r4 = {}
for line in tab4.splitlines():
    if '&' in line and '\\\\' in line:
        cs = [x.strip() for x in line.replace('\\\\', '').split('&')]; r4[cs[0]] = cs[1:]
SYM2 = {'胜': '$\\bullet$', '小胜': '$\\circ$', '测不出差别': '--', '小输': '$\\triangle$', '输': '$\\blacktriangle$'}
def cnt_str(fam, pfx, comps, c):
    cc = collections.Counter(T[(fam, f'{pfx}>{m}|{cellkey(*c)}')]['tier'] for m in comps)
    parts = []
    for k, s in [('胜', '$\\bullet$'), ('小胜', '$\\circ$'), ('测不出差别', '--'), ('小输', '$\\triangle$'), ('输', '$\\blacktriangle$')]:
        if cc.get(k): parts.append(f'{cc[k]}{s}')
    return ' '.join(parts)
for j, c in enumerate(CELLS):
    R.add('表IV', f'+S 计数 {c}', 'figs/tab_ablation.tex', r4['P-DWS vs 4 methods with spillover (+S)'][j],
          cnt_str('FF1', 'pdws', ['greedy_s', 'soc02_s', 'xu_all_s', 'fluid_rs_s'], c), '检 FF1')
    R.add('表IV', f'去溢出 vs12 计数 {c}', 'figs/tab_ablation.tex', r4['P-DWS w/o spillover vs 12 methods'][j],
          cnt_str('FF1', 'pdws_nospill', EXT, c), '检 FF1')
    jp = aarr(c, 'pdws')
    for lab, m, fam in [('P-DWS w/o outage memory', 'pdws_nomem', 'FF2'), ('P-DWS with uniform weights', 'pdws_sq', 'FF2'),
                        ('P-DWS with linear energy bound', 'pdws_eLin', 'FF2'), ('Backlog variant', 'dws0', 'FM1'),
                        ('Backlog variant w/o spillover', 'dws0_nospill', 'FM1')]:
        dm = np.mean(aarr(c, m) - jp)
        t = T[(fam, f'pdws>{m}|{cellkey(*c)}')]
        s = f(dm, 4)
        s = ('+' + s if dm > 0 and s != '0.0000' else ('$-$' + s[1:] if s.startswith('-') else s))
        R.add('表IV', f'{lab} {c}', 'figs/tab_ablation.tex', r4[lab][j], f'{s}\\,{SYM2[t["tier"]]}', 'raw/M1_abl,M1_fast + 检')
pS = lambda i, t: i.split('|')[0] in ('pdws>greedy_s', 'pdws>soc02_s', 'pdws>xu_all_s', 'pdws>fluid_rs_s') and rho_of(i) >= 1
cS = tiers('FF1', pS)
R.add('VII-B', '+S 24/24 胜', 'sec7:20', '24/24', f'{cS.get("胜",0)}/{sum(cS.values())}', '检 FF1')
pN = lambda i, t: i.startswith('pdws_nospill>') and i.split('|')[0].split('>')[1] in EXT and rho_of(i) >= 1
cN = tiers('FF1', pN)
R.add('VII-B', '去溢出 72/72 胜', 'sec7:20', '72/72', f'{cN.get("胜",0)}/{sum(cN.values())}', '检 FF1')
# 溢出价值 + bootstrap（两种口径：8 格全部 / ρ≥1.0 六格；种子级 bootstrap）
for lab_, cs_ in [('ρ≥1.0 六格', hi)]:
    per_seed = np.mean([aarr(c, 'pdws_nospill') - aarr(c, 'pdws') for c in cs_], axis=0)  # 40 个种子
    rng = np.random.default_rng(12345)
    bs = [rng.choice(per_seed, len(per_seed)).mean() for _ in range(20000)]
    R.add('VII-B', f'溢出感知降 J 及 95%CI（{lab_}）', 'sec7:20', '0.0137 [0.0129, 0.0145]',
          f'{f(per_seed.mean(),4)} [{f(np.percentile(bs,2.5),4)}, {f(np.percentile(bs,97.5),4)}]',
          'raw M1_abl.pdws_nospill − M1_fast.pdws，种子级 bootstrap（本核数自设种子）')
for m, lab, pr, prng in [('pdws_nomem', '去记忆', '胜5 小胜1, 0.0042--0.0380', None), ('pdws_sq', '统一权重', '胜6 小胜0, 0.0126--0.0186', None)]:
    ds_ = [np.mean(aarr(c, m) - aarr(c, 'pdws')) for c in hi]
    cc = collections.Counter(T[('FF2', f'pdws>{m}|{cellkey(*c)}')]['tier'] for c in hi)
    R.add('VII-B', lab, 'sec7:22', pr, f'胜{cc["胜"]} 小胜{cc["小胜"]}, {f(min(ds_),4)}--{f(max(ds_),4)}', 'raw+检 FF2')
de = [abs(np.mean(aarr(c, 'pdws_eLin') - aarr(c, 'pdws'))) for c in CELLS]
ce = collections.Counter(T[('FF2', f'pdws>pdws_eLin|{cellkey(*c)}')]['tier'] for c in CELLS)
R.add('VII-B', '线性 ē 8 格测不出，|d|≤0.00011', 'sec7:22', '8 测不出, ≤0.00011', f'{ce["测不出差别"]} 测不出, max|d|={max(de):.6f}', 'raw+检 FF2', ok=(ce['测不出差别'] == 8 and round(max(de), 5) <= 0.00011))
rc = [np.mean(aarr(c, 'rec_clip') - aarr(c, 'pdws')) for c in CELLS]
lower = [x for x in rc if x < 0]; higher = [x for x in rc if x > 0]
R.add('VII-B', '两侧罚描述臂', 'sec7:24', '6 格更低(≤0.0016), 2 格更高(≤0.00003)',
      f'{len(lower)} 格更低(≤{f(-min(lower),4)}), {len(higher)} 格更高(≤{max(higher):.5f})', 'raw M1_abl.rec_clip')

# ---------- 表 IV 下半：分解 ----------
dec = open(os.path.join(PAPER, 'figs', 'tab_decomp.tex')).read()
r5 = {}
for line in dec.splitlines():
    if '&' in line and '\\\\' in line:
        cs = [x.strip() for x in line.replace('\\\\', '').split('&')]; r5[cs[0]] = cs[1:]
U = collections.defaultdict(lambda: collections.defaultdict(dict))
maxerr = 0
for r in fast:
    for m in ('pdws', 'dws0'):
        u = np.array(r['U'][m]); U[(r['N'], r['rho_net'])][m][r['seed']] = (u.mean(), u.max())
        maxerr = max(maxerr, abs(0.5 * u.mean() + 0.5 * u.max() - r['J'][m]))
print('J=0.5Umean+0.5Umax 最大误差', maxerr)
def sgn(x, nd=2):
    s = f(x, nd)
    return ('+' + s) if x > 0 and float(s) != 0 else ('$-$' + s[1:] if s.startswith('-') else s)
dUmax = {}; dUmean = {}
for j, c in enumerate(CELLS):
    ks = sorted(U[c]['pdws'])
    p = np.array([U[c]['pdws'][k] for k in ks]); b = np.array([U[c]['dws0'][k] for k in ks])
    dmx = 100 * np.mean(b[:, 1] - p[:, 1]); dmn = 100 * np.mean(b[:, 0] - p[:, 0])
    dUmax[c] = dmx; dUmean[c] = dmn
    lo = int((p[:, 1] < b[:, 1]).sum()); hi_ = int((p[:, 1] > b[:, 1]).sum()); lom = int((p[:, 0] < b[:, 0]).sum())
    R.add('表IV下', f'ΔUmax {c}', 'figs/tab_decomp.tex', r5['$\\overline{U^{\\max}}$: backlog $-$ P-DWS (pp)'][j], sgn(dmx), 'raw U 向量')
    R.add('表IV下', f'Umax 低/高种子 {c}', 'figs/tab_decomp.tex', r5['Seeds with lower / higher $U^{\\max}$ for P-DWS'][j], f'{lo} / {hi_}', 'raw U')
    R.add('表IV下', f'ΔUmean {c}', 'figs/tab_decomp.tex', r5['$\\overline{U^{\\mathrm{mean}}}$: backlog $-$ P-DWS (pp)'][j], sgn(dmn), 'raw U')
    R.add('表IV下', f'Umean 低种子 {c}', 'figs/tab_decomp.tex', r5['Seeds with lower $U^{\\mathrm{mean}}$ for P-DWS'][j], str(lom), 'raw U')
h = [c for c in CELLS if c[1] >= 1.1]; l = [c for c in CELLS if c[1] <= 1.0]
R.add('VII-C', 'ρ1.1/1.2 四格 Umax 低 0.20--1.50 pp', 'sec7:39', '0.20--1.50', f'{f(min(dUmax[c] for c in h),2)}--{f(max(dUmax[c] for c in h),2)}', 'raw U')
R.add('VII-C', 'Umean 高 0.05--0.72 pp（8 格）', 'sec7:39', '0.05--0.72（全为 P-DWS 更高: True）', f'{f(-max(dUmean.values()),2)}--{f(-min(dUmean.values()),2)}（全为 P-DWS 更高: {all(v<0 for v in dUmean.values())}）', 'raw U')
R.add('VII-C', 'ρ≤1.0 Umax 差 -0.21~+0.05', 'sec7:39', '-0.21 to 0.05', f'{f(min(dUmax[c] for c in l),2)} to {f(max(dUmax[c] for c in l),2)}', 'raw U')

# ---------- 表 V 门槛节点 ----------
m2 = load('M2')
thr = open(os.path.join(PAPER, 'figs', 'tab_threshold.tex')).read()
r6 = {}
for line in thr.splitlines():
    if '&' in line and '\\\\' in line:
        cs = [x.strip() for x in line.replace('\\\\', '').split('&')]
        r6[cs[0].replace('\\textbf{', '').rstrip('}')] = cs[1:]
M2N = dict(pdws='P-DWS', dws0='Backlog variant', greedy='Greedy', soc02='SoC-0.2', fluid_rs='Fluid-RS', fluid='Fluid',
           xu_all='TUSA', haste_h1='HASTE ($H{=}1$\\,s)', soc0='SoC-0', sawada_rr='Group-RR', sawada_mm='Group-MM', sawada_mmw='Group-MMW')
thrv = {}
for m, nm in M2N.items():
    Jm = np.mean([r['J'][m] for r in m2])
    ep = np.mean([r['m'][m]['ep50_mean'] for r in m2])
    lo = np.mean([r['m'][m]['longest50_s_max'] for r in m2])
    ls = np.mean([r['m'][m]['lost50_mean'] for r in m2])
    rs_ = np.mean([r['m'][m]['restarts'] for r in m2])
    thrv[m] = (Jm, ep, lo, ls, rs_)
    mine = [f(Jm, 4), f(ep, 1), f(lo, 0), f(ls, 0), f(rs_, 0)]
    R.add('表V', nm, 'figs/tab_threshold.tex', ' / '.join(r6[nm]), ' / '.join(mine), f'raw/M2 m 字段（{len(m2)} 运行）')
print('restarts 字段样例', m2[0]['m']['pdws']['restarts'], 'n_rows', len(m2))
ext10 = ['greedy', 'soc0', 'soc02', 'xu_all', 'sawada_rr', 'sawada_mm', 'sawada_mmw', 'fluid', 'fluid_rs', 'haste_h1']
p = lambda i, t: i.split('|')[0].split('>')[1] in ext10 and rho_of(i) >= 1
c = tiers('FM2', p)
R.add('VII-D', '门槛节点 60/60', 'sec7:43', '60/60', f'{c.get("胜",0)}/{sum(c.values())}', '检 FM2')
p = lambda i, t: i.split('|')[0].split('>')[1] in ext10 and rho_of(i) == 0.9
c = tiers('FM2', p)
nd = [i for (fa, i), t in T.items() if fa == 'FM2' and p(i, t) and t['tier'] != '胜']
R.add('VII-D', '门槛节点 ρ0.9 19/20，例外 Greedy N9', 'sec7:43', "19/20; ['pdws>greedy|N9ρ0.9'] ['测不出差别']", f'{c.get("胜",0)}/{sum(c.values())}; {nd} {[T[("FM2",i)]["tier"] for i in nd]}', '检 FM2')
better_all = all(thrv['pdws'][k] < thrv[m][k] for m in ext10 if m != 'soc02' for k in (1, 2, 3, 4))
R.add('VII-D', 'P-DWS 段数/最长/丢样/重启 少于除 SoC-0.2 外所有外部基线', 'sec7:45', '是', '是' if better_all else '否', 'raw/M2')
R.add('VII-D', 'SoC-0.2 段数少、重启少', 'sec7:45', '4.3 vs 4.7; 重启更少',
      f'{f(thrv["soc02"][1],1)} vs {f(thrv["pdws"][1],1)}; 重启 {f(thrv["soc02"][4],0)} vs {f(thrv["pdws"][4],0)}；最长 {f(thrv["soc02"][2],0)} vs {f(thrv["pdws"][2],0)}; 丢样 {f(thrv["soc02"][3],0)} vs {f(thrv["pdws"][3],0)}', 'raw/M2', ok=(f(thrv["soc02"][1],1)=='4.3' and f(thrv["pdws"][1],1)=='4.7' and thrv['soc02'][4] < thrv['pdws'][4]))
b, pp = thrv['dws0'], thrv['pdws']
R.add('VII-D', '变体段数/丢样/重启更少，最长断电长 2 s', 'sec7:45', '更少/更少/更少/+2 s',
      f'{"更少" if b[1]<pp[1] else "否"}/{"更少" if b[3]<pp[3] else "否"}/{"更少" if b[4]<pp[4] else "否"}/{b[2]-pp[2]:+.1f} s（表中取整后 {int(round(b[2]))-int(round(pp[2])):+d}）', 'raw/M2', ok=(b[1]<pp[1] and b[3]<pp[3] and b[4]<pp[4] and int(round(b[2]))-int(round(pp[2]))==2))

R.dump(os.path.join(HERE, 'a1_out.json'))
