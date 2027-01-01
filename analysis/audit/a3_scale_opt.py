"""VII-F（规模 R24、λ L1、储能 C1）、VII-G（小实例 R25）、R25 时长探查、图 2/图 3 画图数据。"""
import sys, os, re, collections, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

R = Rec(); T = tests_by_id(); HERE = os.path.dirname(__file__); ROOTP = ROOT
EXT3 = ['greedy', 'soc02', 'fluid_rs']
seeds20 = set(range(81000, 81020))

# ---------------- R24 规模 ----------------
r24 = load('R24'); m1 = load('M1_fast')
combos = collections.defaultdict(list)
for r in r24: combos[(r['N'], r['K'])].append(r)
combos[(9, 20)] = [r for r in m1 if r['N'] == 9 and r['rho_net'] in (1.0, 1.2) and r['seed'] in seeds20]
R.add('VII-F', '规模组合数', 'sec7:74', '16', str(len(combos)), 'raw/R24 + M1_fast(N9K20)')
rs = {}
for (N, K), rows in combos.items():
    assert len(rows) == 40, (N, K, len(rows))
    best = min(EXT3, key=lambda m: np.mean([r['J'][m] for r in rows]))
    jo, jp, _ = seed_pool(rows, best)
    rs[(N, K)] = (best, 1 - jp.sum() / jo.sum())
vals = [v[1] for v in rs.values()]
R.add('VII-F', '规模 r 范围（对三外部最佳）', 'sec7:74', '23--37%（精确 23.36--36.88）', f'{pct(min(vals),0)}--{pct(max(vals),0)}%（精确 {100*min(vals):.2f}--{100*max(vals):.2f}）', 'raw 种子级合并 ρ1.0/1.2')
c = collections.Counter(t['tier'] for (fa, i), t in T.items() if fa == 'FR24' and i.split('|')[1].split('>')[1] in EXT3)
R.add('VII-F', '规模 48/48 胜', 'sec7:74', '48/48', f'{c.get("胜",0)}/{sum(c.values())}', '检 FR24')
c = collections.Counter(t['tier'] for (fa, i), t in T.items() if fa == 'FR24' and i.endswith('pdws>dws0'))
R.add('VII-F', '规模对变体 14 测不出 2 小胜', 'sec7:74', '14/2', f'{c.get("测不出差别",0)}/{c.get("小胜",0)}', '检 FR24')
# 交叉核 N9K20 的 R24 检验 mean 与本核数取法
t = T[('FR24', 'N9K20|pdws>dws0')]; jo, jp, _ = seed_pool(combos[(9, 20)], 'dws0')
print('   N9K20 取法核对 mean d', np.mean(jo - jp), 'vs 检', t['mean'])

# ---------------- L1 λ ----------------
l1 = load('L1')
def Jlam(u, lam):
    u = np.array(u); return (1 - lam) * u.mean() + lam * u.max()
fl = {}
for lam, lab in [(0.0, 'λ0'), (0.25, 'λ0.25'), (0.75, 'λ0.75'), (1.0, 'λ1')]:
    labname = {0.0: 'lam0', 0.25: 'lam0.25', 0.75: 'lam0.75', 1.0: 'lam1'}[lam]
    pl = {(r['N'], r['rho_net'], r['seed']): r['J']['pdws'] for r in l1 if r['label'] == labname}
    p05 = {(r['N'], r['rho_net'], r['seed']): Jlam(r['U']['pdws'], lam) for r in m1}
    ks = sorted(pl)
    # 种子级合并
    def pool(dct):
        g = collections.defaultdict(list)
        for k in ks: g[k[2]].append(dct[k])
        return np.array([np.mean(g[s]) for s in sorted(g)])
    a, b = pool(p05), pool(pl)
    d = a - b   # 正: P-DWS(λ) 更好
    t = T[('FL1b', f'{lab}|pdws(λ)>pdws(0.5)')]
    fl[lam] = (d.mean(), wtl(a, b), t['tier'])
    print(f'   FL1b {lab}: 重算 mean {d.mean():.6f} 检 {t["mean"]:.6f}  wtl {wtl(a,b)} 检 {t["wtl"]}')
    # FL1: P-DWS(λ) 对 dws0/外部（外部按 U 重评）
    for m in ['dws0'] + EXT3:
        om = pool({(r['N'], r['rho_net'], r['seed']): Jlam(r['U'][m], lam) for r in m1})
        t2 = T[('FL1', f'{lab}|pdws>{m}')]
        e1 = abs((om - b).mean() - t2['mean']); e2 = abs((om - a).mean() - t2['mean'])
        print(f'   FL1 {lab} {m}: 检 mean {t2["mean"]:.5f}; 用 P-DWS(λ) 重算 {(om-b).mean():.5f}; 用 P-DWS(0.5) 重算 {(om-a).mean():.5f}  档 {t2["tier"]}')
R.add('VII-F', 'λ 匹配：变化均 <0.001', 'sec7:76', '<0.001', f'max|d|={max(abs(v[0]) for v in fl.values()):.5f}', 'raw L1 vs M1_fast U 重评', ok=max(abs(v[0]) for v in fl.values()) < 0.001)
R.add('VII-F', 'λ0/0.25 更低(小胜)，0.75/1 更高(小输)', 'sec7:76', '小胜,小胜,小输,小输', ','.join(fl[l][2] for l in (0, 0.25, 0.75, 1.0)), '检 FL1b')
R.add('VII-F', 'λ0.75/1: d 与变差种子', 'sec7:76', '-0.00039, -0.00087; 32, 35 of 40', f'{fl[0.75][0]:.5f}, {fl[1.0][0]:.5f}; {fl[0.75][1][2]}, {fl[1.0][1][2]} of 40', 'raw')
R.add('VII-F', '预注册判据（4 中 3）未达', 'sec7:76', '未达（2/4）', f'{sum(fl[l][2]=="小胜" or fl[l][2]=="胜" for l in fl)}/4 改善', '检 FL1b', ok=sum(fl[l][2] in ('小胜', '胜') for l in fl) < 3)
c = {lab: T[('FL1', f'{lab}|pdws>dws0')]['tier'] for lab in ['λ0', 'λ0.25', 'λ0.75', 'λ1']}
R.add('VII-F', 'λ 对变体：0/0.25 小输，0.75/1 小胜', 'sec7:76', '小输,小输,小胜,小胜', ','.join(c.values()), '检 FL1')
ce = collections.Counter(T[('FL1', f'{lab}|pdws>{m}')]['tier'] for lab in ['λ0', 'λ0.25', 'λ0.75', 'λ1'] for m in EXT3)
R.add('VII-F', 'λ 对外部核心基线：“wins 11 of the 12 ... (the twelfth is a marginal win)”', 'sec7:76', '外部核心比较共 12 个：胜 11，小胜 1',
      f'外部核心比较共 {sum(ce.values())} 个：胜 {ce.get("胜",0)}，小胜 {ce.get("小胜",0)}', '检 FL1',
      note='2026-12-29 修订后措辞')

# ---------------- C1 储能 ----------------
lp = {}
for r in load('C1_LP'):
    lp[(int(re.search(r'c(\d+)_', r['label']).group(1)), r['seed'])] = r['res']['exact:lp']['obj']
print('   C1 LP 状态', collections.Counter(r['res']['exact:lp']['status'] for r in load('C1_LP')))
gap = {}
for C in (150, 300, 600, 1200, 2400):
    rows = [r for r in load(f'C1_c{C}') if r['label'] == f'c{C}_lin' and r['N'] == 9 and r['rho_net'] == 1.2 and r['seed'] < 81010]
    assert len(rows) == 10
    gap[C] = {r['seed']: r['J']['pdws_Vc'] - lp[(C, r['seed'])] for r in rows}
gm = [np.mean(list(gap[C].values())) for C in (150, 300, 600, 1200, 2400)]
R.add('VII-F', 'V∝C 臂 J−LB（十个 LP 实例）', 'sec7:78', '0.0293/0.0209/0.0257/0.0497/0.0861', '/'.join(f(x, 4) for x in gm), 'raw C1_c*.pdws_Vc − C1_LP')
dd = np.array([gap[2400][s] - gap[300][s] for s in sorted(gap[300])])
rng = np.random.default_rng(7); bs = [rng.choice(dd, len(dd)).mean() for _ in range(20000)]
R.add('VII-F', '2400 与 300 s 配对差及 95%CI', 'sec7:78', '+0.0651 [0.0557, 0.0758]', f'+{f(dd.mean(),4)} [{f(np.percentile(bs,2.5),4)}, {f(np.percentile(bs,97.5),4)}]', 'raw, 种子 bootstrap（本核数自设种子；CI 第 4 位随种子浮动）',
      ok=(f(dd.mean(), 4) == '0.0651' and abs(np.percentile(bs, 2.5) - 0.0557) < 0.0006 and abs(np.percentile(bs, 97.5) - 0.0758) < 0.0006))
dmap = {}
for v in ('lin', 'A'):
    for C in (1200, 2400):
        rows = [r for r in load(f'C1_c{C}') if r['label'] == f'c{C}_{v}']
        jo, jp, _ = seed_pool(rows, 'dws0', 'pdws_Vc')
        dmap[(v, C)] = (np.mean(jo - jp), -(1 - jp.sum() / jo.sum()), wtl(jo, jp)[2])
R.add('VII-F', 'V∝C 对变体 d（线性 1200/2400，曲线 1200/2400）', 'sec7:78', '-0.0147/-0.0279/-0.0142/-0.0276',
      '/'.join(f(dmap[k][0], 4) for k in [('lin', 1200), ('lin', 2400), ('A', 1200), ('A', 2400)]), 'raw C1 种子级')
hs = [dmap[k][1] for k in dmap]
R.add('VII-F', 'V∝C 对变体 J 高 15.8--27.3%，20/20', 'sec7:78', '15.8--27.3%, [20, 20, 20, 20]', f'{pct(min(hs))}--{pct(max(hs))}%, {[dmap[k][2] for k in dmap]}', 'raw')
tiers = {}
for v in ('lin', 'A'):
    for C in (150, 300, 600, 1200, 2400):
        for arm in ('pdws', 'pdws_Vc'):
            k = ('FC1', f'{v}|c{C}|{arm}>dws0')
            if k in T: tiers[(v, C, arm)] = T[k]['tier']
R.add('VII-F', 'V∝C 臂：150/600 小输，1200/2400 输（两种整流）', 'sec7:78', 'lin:小输,小输,输,输; A:小输,小输,输,输',
      '; '.join(f'{v}:' + ','.join(tiers[(v, C, 'pdws_Vc')] for C in (150, 600, 1200, 2400)) for v in ('lin', 'A')), '检 FC1')
R.add('VII-F', 'V=10 臂：150/2400 小输，600 小胜（300 线性小胜），其余测不出', 'sec7:78', 'lin:小输,小胜,小胜,测不出,小输; A:小输,测不出,小胜,测不出,小输',
      '; '.join(f'{v}:' + ','.join(tiers[(v, C, 'pdws')] for C in (150, 300, 600, 1200, 2400)) for v in ('lin', 'A')), '检 FC1',
      ok=[tiers[('lin', C, 'pdws')] for C in (150, 300, 600, 1200, 2400)] == ['小输', '小胜', '小胜', '测不出差别', '小输'] and
         [tiers[('A', C, 'pdws')] for C in (150, 300, 600, 1200, 2400)] == ['小输', '测不出差别', '小胜', '测不出差别', '小输'])
n4 = sum(1 for k, v in tiers.items() if v == '输')
R.add('VII-F', 'C1 输共 4 个', 'sec7:78', '4', str(n4), '检 FC1')

# ---------------- R25 小实例 ----------------
r25 = {(r['seed'], r['rho_net']): r for r in load('R25')}
meth = {(r['seed'], r['rho_net']): r for r in load('results/small_instances_rerun/R25_methods.jsonl')}
assert set(r25) == set(meth) and len(r25) == 20
proven = []; gaps = []; LB = {}
for k, r in r25.items():
    mi = r['res']['exact:milp']; lpv = r['res']['exact:lp']['obj']
    LB[k] = max(mi['bound'], lpv)
    if mi['status'] == 0: proven.append((k, mi['obj']))
    else: gaps.append((mi['obj'] - mi['bound']) / mi['obj'])
R.add('VII-G', '证到最优个数及其最优 J', 'sec7:88; sec4:19', '2，[0.0, 0.0]', f'{len(proven)}，{[p[1] for p in proven]}', 'raw/R25 exact:milp status')
R.add('VII-G', '其余 18 个剩余 gap', 'sec7:88', '0.021--0.74%（中位 0.081%）', f'{pct(min(gaps),3)}--{pct(max(gaps),2)}%（中位 {pct(np.median(gaps),3)}%）', 'raw (UB−bound)/UB',
      ok=(pct(min(gaps), 3) == '0.021' and pct(max(gaps), 2) == '0.74' and pct(np.median(gaps), 3) == '0.081'))
tl = set(r['res']['exact:milp']['solve_sec'] > 14000 for k, r in r25.items() if r['res']['exact:milp']['status'] != 0)
R.add('IV/VII-G', '18/20 在 4 h 后未证', 'sec4:19', '18/20；未证者都跑满约 14400 s: {True}', f'{20-len(proven)}/20；未证者都跑满约 14400 s: {tl}', 'raw')
M5 = ['pdws', 'dws0', 'greedy', 'soc02', 'fluid_rs']
JLB = {m: np.array([meth[k]['J'][m] - LB[k] for k in sorted(r25)]) for m in M5}
R.add('VII-G', '五种在线方法 J−LB≤0.01 的实例数', 'sec7:88; 摘要', '0/20 each', str({m: int((JLB[m] <= 0.01).sum()) for m in M5}), 'raw', ok=all((JLB[m] <= 0.01).sum() == 0 for m in M5))
R.add('VII-G', 'P-DWS J−LB 范围/中位', 'sec7:88', '0.026--0.061（中位 0.038）', f'{f(JLB["pdws"].min(),3)}--{f(JLB["pdws"].max(),3)}（中位 {f(np.median(JLB["pdws"]),3)}）', 'raw')
allmin = min((JLB[m].min(), m) for m in M5)
R.add('VII-G', '所有在线方法 J−LB 最小值', 'sec7:88', '0.0177 (greedy)', f'{f(allmin[0],4)} ({allmin[1]})', 'raw')
R.add('摘要/结论', '没有在线方法与整数最优相差在 0.01 以内', 'sec_abstract:1; sec9:3', '最小 J−LB>0.01', f'最小 J−LB={allmin[0]:.4f}', 'raw',
      ok=allmin[0] > 0.01, note='正文用 LB（MILP 对偶界与 LP 取大）判；18 个实例最优值未知，但 J−J^opt ≥ J−UB，UB−LB≤0.74%·UB，结论成立')
jjo = {m: [meth[k]['J'][m] - p for k, p in sorted(proven)] for m in M5}
R.add('VII-G', '两个证优实例 J−J^opt（P-DWS/变体/Greedy）', 'sec7:88', '0.0552/0.0341, 0.0525/0.0242, 0.0489/0.0300',
      ', '.join('/'.join(f(x, 4) for x in jjo[m]) for m in ['pdws', 'dws0', 'greedy']), 'raw')
dpb = np.array([meth[k]['J']['pdws'] - meth[k]['J']['dws0'] for k in sorted(r25)])
mp = np.mean([meth[k]['J']['pdws'] for k in r25]); mb = np.mean([meth[k]['J']['dws0'] for k in r25])
R.add('VII-G', 'P-DWS 高于变体实例数、平均差、平均 J 高 %', 'sec7:88; 摘要; 结论', '20/20, 0.0067, 3.9%', f'{int((dpb>0).sum())}/20, {f(dpb.mean(),4)}, {pct(mp/mb-1)}%', 'raw',
      note=f'按 r=1−ΣJ_P/ΣJ_c 口径为 r={pct(1-mp/mb)}%（即 P-DWS 高 {pct(mp/mb-1)}%）；两种写法一致')
bestc = collections.Counter(min(M5, key=lambda m: meth[k]['J'][m]) for k in r25)
R.add('VII-G', '最低 J 的方法计数', 'sec7:88', "{'greedy': 3, 'dws0': 17}", str(dict(bestc)), 'raw')
for rho, paper in [(1.6, '1.43'), (2.0, '1.72')]:
    ks = [k for k in r25 if k[1] == rho]
    du = [max(meth[k]['U']['pdws']) - max(meth[k]['U']['dws0']) for k in ks]
    dm = [np.mean(meth[k]['U']['pdws']) - np.mean(meth[k]['U']['dws0']) for k in ks]
    R.add('VII-G', f'ρ{rho} Umax 高（pp）、10/10、Umean 更低', 'sec7:90', f'{paper}, 10/10, 更低', f'{f(100*np.mean(du),2)}, {sum(x>0 for x in du)}/10, Umean 差 {100*np.mean(dm):+.2f} pp（更低 {sum(x<0 for x in dm)}/10）', 'raw',
          ok=(f(100 * np.mean(du), 2) == paper and sum(x > 0 for x in du) == 10 and np.mean(dm) < 0))

# ---------------- R25 时长探查 ----------------
pr = load('results/probe_horizon/out.jsonl')
g = collections.defaultdict(list)
for r in pr: g[r['label']].append(100 * (max(r['U']['pdws']) - max(r['U']['dws0'])))
for lab in sorted(g): print(f'   探查 {lab}: ΔUmax(P−变体) 均值 {np.mean(g[lab]):+.2f} pp  n={len(g[lab])}')
R.add('VII-G', '探查 600 s：P-DWS Umax 高约 1.1--1.3 pp', 'sec7:90', '1.1--1.3', f'{np.mean(g["K8_T600_rho1.6"]):+.2f}/{np.mean(g["K8_T600_rho2.0"]):+.2f}', 'results/probe_horizon/out.jsonl',
      ok=(1.05 <= np.mean(g['K8_T600_rho1.6']) <= 1.35 and 1.05 <= np.mean(g['K8_T600_rho2.0']) <= 1.35))
R.add('VII-G', '探查 3600 s：P-DWS Umax 低 1.8--2.2 pp', 'sec7:90', '-1.8--2.2', f'T3600: {np.mean(g["K8_T3600_rho1.6"]):+.2f}/{np.mean(g["K8_T3600_rho2.0"]):+.2f}; T3910s3600: {np.mean(g["K8_T3910s3600_rho1.6"]):+.2f}/{np.mean(g["K8_T3910s3600_rho2.0"]):+.2f}', 'results/probe_horizon/out.jsonl',
      ok=(-2.25 <= np.mean(g['K8_T3600_rho2.0']) <= -1.75 and -2.25 <= np.mean(g['K8_T3600_rho1.6']) <= -1.75))
R.add('VII-G', '探查 K=16（600 s）不翻转', 'sec7:90', '不翻转（仍为正）', f'{np.mean(g["K16_T600_rho1.6"]):+.2f}/{np.mean(g["K16_T600_rho2.0"]):+.2f}', 'results/probe_horizon/out.jsonl',
      ok=np.mean(g['K16_T600_rho1.6']) > 0 and np.mean(g['K16_T600_rho2.0']) > 0)
R.add('VII-G', '探查用开发种子', 'sec7:90', 'development seeds', f'seeds {min(r["seed"] for r in pr)}–{max(r["seed"] for r in pr)}（非测试段 81000–81039）', 'raw', ok=min(r['seed'] for r in pr) >= 90000)

# ---------------- 图 2 / 图 3 画图数据 vs 原始 ----------------
fr = json.load(open(os.path.join(HERE, '..', 'figs', 'fig_robust_numbers.json')))
fs = json.load(open(os.path.join(HERE, '..', 'figs', 'fig_scale_numbers.json')))
print('   fig_robust 键', list(fr.keys())[:20]); print('   fig_scale 键', list(fs.keys())[:20])

R.dump(os.path.join(HERE, 'a3_out.json'))
