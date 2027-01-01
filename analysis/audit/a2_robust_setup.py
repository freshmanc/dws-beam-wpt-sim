"""VII-D 后半（图 2g / M2s）、VII-E（图 2a–f）、命题 2 诊断、VI 场景散数、V 节耗时。"""
import sys, os, re, collections, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

R = Rec(); T = tests_by_id(); HERE = os.path.dirname(__file__)
CORE = ['pdws', 'dws0', 'greedy', 'soc02', 'fluid_rs']
EXT3 = ['greedy', 'soc02', 'fluid_rs']

def by_label(rows):
    g = collections.defaultdict(list)
    for r in rows: g[r['label']].append(r)
    return g

def nominal(spec, label, seeds):
    rows = [r for r in load(spec) if r['label'] == label and r['seed'] in seeds]
    return rows

def meanJ(rows, m): return float(np.mean([r['J'][m] for r in rows]))

def seedpool(rows, m_o, m_p='pdws'):
    jo, jp, ks = seed_pool(rows, m_o, m_p)
    return jo, jp

# ---------------- M2s（13 档）----------------
m2s = by_label(load('M2s'))
seeds20 = set(range(81000, 81020))
nomM2 = nominal('M2', 'thr_obs', seeds20)
assert len(nomM2) == 160
R.add('VII-D', 'M2s 档数', 'sec7:55', '13', str(len(m2s)), 'raw/M2s')
win36 = []; nd_backlog = []
for lab, rows in m2s.items():
    assert len(rows) == 160
    if lab == 'rejoin300':
        continue
    for m in EXT3:
        win36.append((lab, m, T[('FM2s', f'{lab}|pdws>{m}')]['tier'], T[('FM2s', f'{lab}|pdws>{m}')]['sig_all']))
    nd_backlog.append((lab, T[('FM2s', f'{lab}|pdws>dws0')]['tier']))
R.add('VII-D', '除 rejoin 外对三外部核心 36/36 胜', 'sec7:55', '36/36', f'{sum(t[2]=="胜" for t in win36)}/{len(win36)}', '检 FM2s')
R.add('VII-D', '其余 12 档中 11 档对变体测不出', 'sec7:55', '11/12（hold 为胜）',
      f'{sum(t[1]=="测不出差别" for t in nd_backlog)}/{len(nd_backlog)}；非测不出: {[t for t in nd_backlog if t[1]!="测不出差别"]}', '检 FM2s',
      ok=sum(t[1] == "测不出差别" for t in nd_backlog) == 11 and dict(nd_backlog)['hold'] == '胜')
h = m2s['hold']
R.add('VII-D', 'hold：变体 0.091→0.218，P-DWS 0.091→0.091', 'sec7:55', '0.091→0.218; 0.091→0.091',
      f'{f(meanJ(nomM2,"dws0"),3)}→{f(meanJ(h,"dws0"),3)}; {f(meanJ(nomM2,"pdws"),3)}→{f(meanJ(h,"pdws"),3)}', 'raw/M2s hold + raw/M2 同种子')
jo, jp = seedpool(h, 'dws0')
R.add('VII-D', 'hold d vs 变体', 'sec7:55', '0.1275', f(np.mean(jo - jp), 4), 'raw', note=f'检 FM2s 档={T[("FM2s","hold|pdws>dws0")]["tier"]}')
rj = m2s['rejoin300']
R.add('VII-D', 'rejoin：P-DWS 0.091→0.523', 'sec7:55', '0.091→0.523', f'{f(meanJ(nomM2,"pdws"),3)}→{f(meanJ(rj,"pdws"),3)}', 'raw')
inc = {m: meanJ(rj, m) - meanJ(nomM2, m) for m in CORE}
R.add('VII-D', 'rejoin 增量 P/变体/SoC-0.2/Greedy/Fluid-RS', 'sec7:55', '0.432/0.374/0.218/0.167/0.442',
      '/'.join(f(inc[m], 3) for m in ['pdws', 'dws0', 'soc02', 'greedy', 'fluid_rs']), 'raw')
for m, pd_, pr in [('dws0', '-0.0569', '12.2'), ('greedy', '-0.2098', '67.1'), ('soc02', '-0.1673', '47.1')]:
    jo, jp = seedpool(rj, m)
    dm, r = d_r(jo, jp)
    t = T[('FM2s', f'rejoin300|pdws>{m}')]
    R.add('VII-D', f'rejoin vs {m}: d, J 高 %, 输/种子', 'sec7:55', f'{pd_}, {pr}%, 输, 20/20',
          f'{f(dm,4)}, {pct(-r)}%, {t["tier"]}, {wtl(jo,jp)[2]}/20', 'raw + 检 FM2s')
t = T[('FM2s', 'rejoin300|pdws>fluid_rs')]
R.add('VII-D', 'rejoin vs Fluid-RS 测不出', 'sec7:55', '测不出差别', t['tier'], '检 FM2s')
nloss = sum(1 for t in tests() if t['tier'] == '输')
R.add('VII-D/F', '718 个检验中“输”共 7 个', 'sec7:55; sec7:78', '7/718', f'{nloss}/{len(tests())}', '检')
nsmall = sum(1 for t in tests() if t['tier'] == '小输')
print('   (参考) 小输个数', nsmall)

# ---------------- 命题 2 诊断（直接读原始 diag 字段）----------------
runs = 0; viol = 0; vp = 0; over = collections.Counter(); runs_by = collections.Counter()
for fn in sorted(os.listdir(RAW)):
    if not fn.endswith('.jsonl'): continue
    for r in load(fn[:-6]):
        for m, z in (r.get('diag') or {}).items():
            if not z: continue
            runs += 1; runs_by[fn[:-6]] += 1
            viol += z['viol']; vp += z['viol_phys']
            kap = 5.0 / z['V'] if m == 'pdws_Vc' else 0.5
            if z['dth_max'] > kap + 1e-9: over[(fn[:-6], m)] += 1
R.add('VII-D', 'P-DWS 及各臂运行数', 'sec7:57', '14,360', f'{runs:,}', 'raw diag 字段（全部 23 个 spec）')
R.add('VII-D', '影子不截断违例', 'sec7:57', '0（never violated）', str(viol), 'raw diag.viol', ok=viol == 0)
R.add('VII-D', '正权重节点物理溢出节点秒', 'sec7:57', '10,808,835', f'{vp:,}', 'raw diag.viol_phys')
thr_runs = sum(1 for r in load('M2')) + sum(1 for r in load('M2s'))
n_m2s = runs_by['M2s']
R.add('VII-D', 'θ 步长超限运行', 'sec7:57', '279 of the 2,080 one-factor threshold-node runs (report period 1 s, delay 5 s)',
      f'{sum(over.values())}（全部在 {dict(over)}）；单因素门槛节点（M2s）P-DWS 运行 {n_m2s}', 'raw diag.dth_max vs μ·d',
      ok=(sum(over.values()) == 279 and set(over) == {('M2s', 'pdws')} and n_m2s == 2080),
      note='2026-12-29 修订后措辞：分母限定为单因素门槛节点运行（M2s 2,080）；超限档位 per1/delay5 见偏离记录第 4 条')

# ---------------- VII-E（图 2a–f）----------------
FAM = {'R21': 'FR21', 'R22': 'FR22', 'R23': 'FR23', 'R26': 'FR26', 'R27': 'FR27', 'R28': 'FR28'}
allwin = []; notsig = []
for spec, fam in FAM.items():
    for (fa, i), t in T.items():
        if fa == fam and i.split('|')[1].split('>')[1] in EXT3:
            allwin.append(t['tier'] == '胜');
            if not t['sig_all']: notsig.append(i)
R.add('VII-E', '(a)–(f) 对三外部核心全胜且全体显著', 'sec7:60', '全胜/全体显著', f'胜 {sum(allwin)}/{len(allwin)}；非全体显著 {notsig}', '检 FR21–28',
      ok=all(allwin) and not notsig)
for lab in ['yuB', 'stress']:
    tt = [T[('FM1B', f'{lab}|pdws>{m}')]['tier'] for m in EXT3]; tb = T[('FM1B', f'{lab}|pdws>dws0')]['tier']
    R.add('VII-E', f'{lab}: 三外部胜, 对变体测不出', 'sec7:60', '胜胜胜/测不出', f'{"".join(x[0] for x in tt)}/{tb}', '检 FM1B', ok=(all(x == '胜' for x in tt) and tb == '测不出差别'))
def tiers_of(fam, labels):
    return {l: (T[(fam, f'{l}|pdws>dws0')]['tier'], T[(fam, f'{l}|pdws>dws0')]['sig_all']) for l in labels}
arr_ = tiers_of('FR23', ['ph5', 'ph10', 'ph20', 'fail5', 'fail10'])
R.add('VII-E', '阵列误差 4/5 小胜', 'sec7:62', '4/5 小胜', f'{sum(v[0]=="小胜" for v in arr_.values())}/5 {arr_}', '检 FR23', ok=sum(v[0] == "小胜" for v in arr_.values()) == 4)
dt_ = tiers_of('FR26', ['dt0.5', 'dt2', 'dt5'])
R.add('VII-E', '三种时隙都小胜', 'sec7:62', '3/3', f'{sum(v[0]=="小胜" for v in dt_.values())}/3 {dt_}', '检 FR26', ok=sum(v[0] == "小胜" for v in dt_.values()) == 3)
pos_ = tiers_of('FR21', ['pos0.02', 'pos0.05', 'pos0.2'])
R.add('VII-E', 'σ=0.2 m 小胜', 'sec7:62', '小胜(仅 0.2)', str(pos_), '检 FR21', ok=pos_['pos0.2'][0] == '小胜' and pos_['pos0.05'][0] != '小胜')
g_ = tiers_of('FR27', ['gerr1', 'gerr3'])
R.add('VII-E', '1 dB 小胜', 'sec7:62', '小胜', str(g_['gerr1']), '检 FR27', ok=g_['gerr1'][0] == '小胜')
es = [i for (fa, i), t in T.items() if fa == 'FR22' and i.endswith('pdws>dws0')]
R.add('VII-E', '七个溢出阈值都测不出', 'sec7:62', '7/7', f'{sum(T[("FR22",i)]["tier"]=="测不出差别" for i in es)}/{len(es)}', '检 FR22')
summ_nonsig = [k for d_ in (arr_, dt_, pos_, g_) for k, v in d_.items() if v[0] == '小胜' and not v[1]]
summ_sig = [k for d_ in (arr_, dt_, pos_, g_) for k, v in d_.items() if v[0] == '小胜' and v[1]]
R.add('VII-E', '跨族概括句是否只用全体显著的比较（第 3 行自设规则）', 'sec7:3 vs sec7:62', '全体显著: ph20,fail5,fail10,dt0.5,dt5,pos0.2；族内: ph10,dt2,gerr1',
      f'全体显著: {",".join(summ_sig)}；族内: {",".join(summ_nonsig)}', '检 sig_all',
      ok=(sorted(summ_sig) == sorted(['ph20', 'fail5', 'fail10', 'dt0.5', 'dt5', 'pos0.2']) and sorted(summ_nonsig) == sorted(['ph10', 'dt2', 'gerr1']))
      ,
      note='第 62 行概括了 FR23/FR26/FR21/FR27 四个族')

# Rician
m1 = load('M1_fast'); nomA = [r for r in m1 if r['seed'] in seeds20]; assert len(nomA) == 160
r28 = by_label(load('R28'))
pct_hi = []; wl = []
for K in ['rice5.5', 'rice3.2', 'rice-4.3']:
    jo, jp = seedpool(r28[K], 'dws0'); dm, r = d_r(jo, jp); pct_hi.append(pct(-r)); wl.append(wtl(jo, jp)[2])
R.add('VII-E', '衰落对变体 J 高 %（K=5.5/3.2/-4.3）、20/20', 'sec7:64', '4.6/5.9/7.2, [20, 20, 20]', f'{"/".join(pct_hi)}, {wl}', 'raw/R28 种子级')
R.add('VII-E', '衰落三档都小输', 'sec7:64', '小输×3', str([T[('FR28', f'{K}|pdws>dws0')]['tier'] for K in ['rice5.5', 'rice3.2', 'rice-4.3']]), '检 FR28',
      ok=all(T[('FR28', f'{K}|pdws>dws0')]['tier'] == '小输' for K in ['rice5.5', 'rice3.2', 'rice-4.3']))
paperdJ = dict(pdws='0.020/0.026/0.038', dws0='0.015/0.019/0.029', soc02='0.019/0.025/0.037', fluid_rs='0.014/0.019/0.028', greedy='0.045/0.058/0.080')
for m in CORE:
    v = [meanJ(r28[K], m) - meanJ(nomA, m) for K in ['rice5.5', 'rice3.2', 'rice-4.3']]
    R.add('VII-E', f'衰落 ΔJ {m}', 'sec7:64', paperdJ[m], '/'.join(f(x, 3) for x in v), 'raw/R28 − raw/M1_fast 同种子')
ok = all(meanJ(r28[K], 'pdws') < min(meanJ(r28[K], m) for m in EXT3) and meanJ(r28[K], 'pdws') > meanJ(r28[K], 'dws0') for K in r28)
R.add('VII-E', '衰落下 P-DWS 低于三外部、高于变体', 'sec7:64', '是', '是' if ok else '否', 'raw/R28')
# 3 dB
r27 = by_label(load('R27'))
jo, jp = seedpool(r27['gerr3'], 'dws0'); dm, r = d_r(jo, jp); t = T[('FR27', 'gerr3|pdws>dws0')]
R.add('VII-E', '3 dB 对变体 d、J 高 %、档、全体显著', 'sec7:64', '-0.0090, 2.0%, 小输, 全体显著', f'{f(dm,4)}, {pct(-r)}%, {t["tier"]}, {"全体显著" if t["sig_all"] else "否"}', 'raw/R27 + 检')
rise = [meanJ(r27['gerr3'], m) - meanJ(nomA, m) for m in CORE]
R.add('VII-E', '3 dB 各方法 J 升幅', 'sec7:64', '0.36--0.41', f'{f(min(rise),2)}--{f(max(rise),2)}', 'raw/R27 − M1_fast 同种子')
eg = [r['diag']['pdws'].get('emax_gain') for r in r27['gerr3']]
print('   3dB emax_gain 样例', eg[:3], ' ē/L 范围', min(r['diag']['pdws']['emax_over_L'] for r in r27['gerr3']), max(r['diag']['pdws']['emax_over_L'] for r in r27['gerr3']))
gN = {N: sorted(set(round(r['diag']['pdws']['emax_gain'][0], 2) for r in r27['gerr3'] if r['N'] == N)) for N in (9, 16)}
R.add('VII-E', '3 dB 使 ē 放大 11.6（N=9）至 13.0 倍（N=16）', 'sec7:64', '11.6 (N=9) to 13.0 (N=16)', f'diag.pdws.emax_gain：N=9(K=20) {gN[9]}，N=16(K=40) {gN[16]}', 'raw/R27 diag；预注册 §6.4 公式（K=20 时 11.6）',
      ok=(len(gN[9]) == 1 and len(gN[16]) == 1 and f(gN[9][0], 1) == '11.6' and f(gN[16][0], 1) == '13.0'), note='2026-12-29 修订后措辞')

# ---------------- VI 场景散数 ----------------
for N, paper in [(9, '0.913/1.014/1.116/1.217'), (16, '0.911/1.013/1.114/1.215')]:
    v = [np.mean([r['info']['agg']['D_over_Sav'] for r in m1 if r['N'] == N and r['rho_net'] == rho]) for rho in (0.9, 1.0, 1.1, 1.2)]
    R.add('VI', f'实际供需比 N={N}', 'sec6:4', paper, '/'.join(f(x, 3) for x in v), 'raw/M1_fast info.agg.D_over_Sav')
for N, paper in [(9, '0.124'), (16, '0.104')]:
    vals = {rho: np.mean([r['info']['off_frac'] for r in m1 if r['N'] == N and r['rho_net'] == rho]) for rho in (0.9, 1.0, 1.1, 1.2)}
    R.add('VI', f'停机占比 N={N}', 'sec6:4', paper, f(vals[0.9], 3) + f'（各 ρ: {[round(x,4) for x in vals.values()]}）', 'raw info.off_frac', ok=f(vals[0.9], 3) == paper)
ev = {(N, rho): np.mean([r['info']['n_events'] for r in m1 if r['N'] == N and r['rho_net'] == rho]) for N in (9, 16) for rho in (0.9, 1.0, 1.1, 1.2)}
R.add('VI', '每次运行工人进入次数', 'sec6:4', '4.7', f'{sorted(set(round(x,3) for x in ev.values()))}', 'raw info.n_events', ok=all(f(x, 1) == '4.7' for x in ev.values()))
for N, paper in [(9, '3.88--5.18'), (16, '3.60--4.80')]:
    v = [np.mean([r['info']['load_mW_scaled'] for r in m1 if r['N'] == N and r['rho_net'] == rho]) for rho in (0.9, 1.2)]
    v2 = [np.mean([r['info']['load_mW'] for r in m1 if r['N'] == N and r['rho_net'] == rho]) for rho in (0.9, 1.2)]
    R.add('VI', f'曲线下平均节点负载 N={N}', 'sec6:4', paper, f'{f(v[0],2)}--{f(v[1],2)}（load_mW 字段为 {f(v2[0],2)}--{f(v2[1],2)}）', 'raw info.load_mW_scaled', ok=f'{f(v[0],2)}--{f(v[1],2)}' == paper)
# 实际比 "约高 1%"
allr = [np.mean([r['info']['agg']['D_over_Sav'] for r in m1 if r['N'] == N and r['rho_net'] == rho]) / rho - 1 for N in (9, 16) for rho in (0.9, 1.0, 1.1, 1.2)]
p3 = [round(np.mean([r['info']['agg']['D_over_Sav'] for r in m1 if r['N'] == N and r['rho_net'] == rho]), 3) / rho - 1 for N in (9, 16) for rho in (0.9, 1.0, 1.1, 1.2)]
R.add('VI', '实际比比名义高 1.2--1.5%（按正文 8 个三位小数值）', 'sec6:4', '1.2--1.5%', f'{min(p3)*100:.1f}--{max(p3)*100:.1f}%（原始精度 {min(allr)*100:.2f}--{max(allr)*100:.2f}%）', 'raw', ok=(f'{min(p3)*100:.1f}--{max(p3)*100:.1f}' == '1.2--1.5' and min(allr) >= 0.012 and max(allr) <= 0.015))

# ---------------- V 节耗时 ----------------
for m, paper in [('pdws', '1.9/9.9'), ('dws0', '1.8/9.8')]:
    v = [np.median([r['sec'][m] / r['T'] * 1000 for r in m1 if r['N'] == N]) for N in (9, 16)]
    R.add('V', f'每时隙中位耗时 {m} (ms)', 'sec5:140', paper, '/'.join(f(x, 1) for x in v), 'raw/M1_fast sec ÷ T(3910)')

# ---------------- 表 II 计数 ----------------

R.dump(os.path.join(HERE, 'a2_out.json'))
