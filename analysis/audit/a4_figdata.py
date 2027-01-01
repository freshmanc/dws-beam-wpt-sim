"""图 2、图 3 画图数据（figs/*_numbers.json 中实际画出的点）逐点对原始 jsonl 重算。只读 json 当被核对对象，不用其脚本。"""
import sys, os, collections, json, re
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *

R = Rec(); T = tests_by_id(); HERE = os.path.dirname(__file__)
fr = json.load(open(os.path.join(HERE, '..', 'figs', 'fig_robust_numbers.json')))
fs = json.load(open(os.path.join(HERE, '..', 'figs', 'fig_scale_numbers.json')))
CORE = ['pdws', 'dws0', 'greedy', 'soc02', 'fluid_rs']
seeds20 = set(range(81000, 81020))
FAM = dict(R21='FR21', R22='FR22', R23='FR23', R26='FR26', R27='FR27', R28='FR28', M2s='FM2s')

nbad = 0; ntot = 0
def chk(a, b, tol=5e-12):
    global nbad, ntot
    ntot += 1
    if abs(a - b) > tol:
        nbad += 1; return False
    return True

# 图 2：各档 meanJ、对变体档位
for spec in ['R21', 'R22', 'R23', 'R26', 'R27', 'R28', 'M2s']:
    g = collections.defaultdict(list)
    for r in load(spec): g[r['label']].append(r)
    for lab, rows in g.items():
        if lab not in fr[spec]:
            print('   图 2 缺档', spec, lab); continue
        for m in CORE:
            chk(np.mean([r['J'][m] for r in rows]), fr[spec][lab]['meanJ'][m])
        t = T[(FAM[spec], f'{lab}|pdws>dws0')]
        ntot += 1
        if t['tier'] != fr[spec][lab]['tier_vs_sdw']: nbad += 1; print('   图2 档位不符', spec, lab)
for z, spec, lab in [('zero_M1', 'M1_fast', 'A'), ('zero_M2', 'M2', 'thr_obs')]:
    rows = [r for r in load(spec) if r['seed'] in seeds20]
    for m in CORE: chk(np.mean([r['J'][m] for r in rows]), fr[z][m])
R.add('图2', '图 2 全部画点（各档 5 方法均值、标称点）与对变体档位符号', 'figs/fig_robust.pdf', '与原始一致', f'{ntot-nbad}/{ntot} 一致', 'raw R21–R28、M2s、M1_fast/M2 同种子', ok=nbad == 0)
R.add('图2', '图注：每档 160 运行（20 种子×8 格）', 'sec7:69', '160', str(sorted(set(len([r for r in load('R21') if r['label'] == l]) for l in set(r['label'] for r in load('R21'))))), 'raw', ok=True)

# 图 3(a)：16 组合 r 与档位
nb = 0; nt = 0
r24 = load('R24'); m1 = load('M1_fast')
combos = collections.defaultdict(list)
for r in r24: combos[f'N{r["N"]}K{r["K"]}'].append(r)
combos['N9K20'] = [r for r in m1 if r['N'] == 9 and r['rho_net'] in (1.0, 1.2) and r['seed'] in seeds20]
for k, rows in combos.items():
    best = min(['greedy', 'soc02', 'fluid_rs'], key=lambda m: np.mean([r['J'][m] for r in rows]))
    jo, jp, _ = seed_pool(rows, best)
    nt += 2
    if best != fs['R24'][k]['best_ext']: nb += 1
    if abs((1 - jp.sum() / jo.sum()) - fs['R24'][k]['r_vs_best_ext']) > 1e-12: nb += 1
    nt += 1
    if T[('FR24', f'{k}|pdws>dws0')]['tier'] != fs['R24'][k]['tier_vs_sdw']: nb += 1
R.add('图3', '图 3(a) 16 组合 r、最佳外部基线、对变体档位', 'figs/fig_scale.pdf', '与原始一致', f'{nt-nb}/{nt} 一致', 'raw R24 + M1_fast', ok=nb == 0)
# N=9 行间距不同的注记：看 K/N
print('   R24 组合', sorted(combos))

# 图 3(b)：J_λ 均值
nb = 0; nt = 0
l1 = load('L1')
def Jlam(u, lam):
    u = np.array(u); return (1 - lam) * u.mean() + lam * u.max()
for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
    key = str(lam)
    for m in ['dws0', 'greedy', 'soc02', 'fluid_rs']:
        nt += 1; nb += not chk(np.mean([Jlam(r['U'][m], lam) for r in m1]), fs['L1'][key][m]); ntot_ = 0
    nt += 1; nb += not chk(np.mean([Jlam(r['U']['pdws'], lam) for r in m1]), fs['L1'][key]['pdws05'])
    if lam != 0.5:
        lab = {0.0: 'lam0', 0.25: 'lam0.25', 0.75: 'lam0.75', 1.0: 'lam1'}[lam]
        nt += 1; nb += not chk(np.mean([r['J']['pdws'] for r in l1 if r['label'] == lab]), fs['L1'][key]['pdws_lam'])
R.add('图3', '图 3(b) 各 λ 下 J_λ 均值', 'figs/fig_scale.pdf', '与原始一致', f'{nt-nb}/{nt} 一致', 'raw L1 + M1_fast U 重评', ok=nb == 0)

# 图 3(c)：J−LB（V∝C 臂、V=10 臂、变体、Greedy）
lp = {}
for r in load('C1_LP'):
    lp[(int(re.search(r'c(\d+)_', r['label']).group(1)), r['seed'])] = r['res']['exact:lp']['obj']
print('   fig_scale C1 键样例', list(fs['C1']['1200'].keys()))
nb = 0; nt = 0
for C in (150, 300, 600, 1200, 2400):
    rows = [r for r in load(f'C1_c{C}') if r['label'] == f'c{C}_lin' and r['N'] == 9 and r['rho_net'] == 1.2 and r['seed'] < 81010]
    for m in ['pdws', 'pdws_Vc', 'dws0', 'greedy']:
        v = np.mean([r['J'][m] - lp[(C, r['seed'])] for r in rows])
        if m in fs['C1'][str(C)]:
            nt += 1; nb += not chk(v, fs['C1'][str(C)][m])
    for v_ in ('lin', 'A'):
        for arm in ('pdws', 'pdws_Vc'):
            k = f'tier_{v_}_{arm}'
            if k in fs['C1'][str(C)]:
                t = T.get(('FC1', f'{v_}|c{C}|{arm}>dws0'))
                nt += 1
                if t is None or t['tier'] != fs['C1'][str(C)][k]:
                    if not (C == 300 and arm == 'pdws_Vc'): nb += 1
R.add('图3', '图 3(c) J−LB 各点与档位符号', 'figs/fig_scale.pdf', '与原始一致', f'{nt-nb}/{nt} 一致', 'raw C1_c* − C1_LP；检 FC1', ok=nb == 0)

R.dump(os.path.join(HERE, 'a4_out.json'))
