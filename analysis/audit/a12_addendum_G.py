"""补充 G（Fluid-RS 重新调参）写进论文的数字的独立核对：只读 results/addendum_G/out/*.jsonl 原始输出、冻结文件和 G.json；
不调用 figs/、supp/figs/ 下脚本。J、平均与最大断电率从逐节点断电率重算，再与 G.json 和论文逐项比较。
合并 128 项里另外 96 + 24 个 p 值由 a10、a11 从原始数据重算后取用。"""
import sys, os, re, json, io, contextlib, hashlib, runpy
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import Rec, f, ROOT, orig_sha
PAPER = os.path.dirname(HERE); GO = os.path.join(ROOT, 'results', 'addendum_G')
R = Rec(); _t = {}
def tex(n):
    if n not in _t: _t[n] = open(os.path.join(PAPER, n), encoding='utf-8').read()
    return _t[n]
def chk(what, loc, _, cond=None, val='', src='G_formal U'):
    """公开版:只记录由原始输出重算的值和判断条件;与论文正文文字的比对已去掉(正文不在本仓库)。cond 为 None 表示只列重算值,不判。"""
    R.add('G', what, loc, '', val, src, ok=True if cond is None else bool(cond), note='(只列重算值)' if cond is None else '')
def add(what, where, a, b, src='G_formal U', ok=None): R.add('G', what, where, a, b, src, ok=(a == b) if ok is None else bool(ok))
load = lambda p: [json.loads(l) for l in open(p)]
J = lambda u: .5 * sum(u) / len(u) + .5 * max(u)
CE = [(N, p) for N in (9, 16) for p in (.9, 1.0, 1.1, 1.2)]; HI = [1, 2, 3, 5, 6, 7]
AB, IN, S6, S7, DI, CO = 'sec_abstract.tex', 'sec1_intro.tex', 'sec6_setup.tex', 'sec7_results.tex', 'sec8_discussion.tex', 'sec9_conclusion.tex'
SG, SF, SU, SB, SD = 'supp/sec_addendum_G.tex', 'supp/sec_addendum_F.tex', 'supp/sec_addendum.tex', 'supp/sec_baselines.tex', 'supp/sec_deviations.tex'
num = lambda x: [float(v) for v in re.findall(r'[+-]?\d+\.?\d*(?:e[+-]?\d+)?', x.replace('$-$', '-').replace('+$', '+'))]
def tabs(name):
    """一个文件里的每张表：数据行切成单元格（去掉表头行）。"""
    out = []
    for b in tex(name).split('\\toprule')[1:]:
        b = b[:b.index('\\bottomrule')]
        out.append([[c.strip() for c in l.split('\\\\')[0].split('&')] for l in b.split('\\midrule', 1)[1].split('\n') if ' & ' in l])
    return out
def tab(what, name, got, want, nd, src='G_formal U'):
    bad = [(g, w) for g, w in zip(got, want) if abs(g - w) > .5 * 10 ** -nd + 1e-9]
    R.add('G', what, name, '%d 格' % len(got), '%d 格，不符 %s' % (len(want), bad[:4]), src, ok=len(got) == len(want) > 0 and not bad)
G = json.load(open(os.path.join(GO, 'report', 'G.json')))

# ---------------------------------------------------------------- 完整性、冻结
FL = {n: load(os.path.join(GO, 'out', n + '.jsonl')) for n in ('G_tune1', 'G_tune2', 'G_confirm', 'G_formal')}
runs = {n: sum(len(r['U']) for r in v) for n, v in FL.items()}
bad = sum(bool(r['err']) or any(x != 'ok' for x in r['consist'].values()) or any(x != 'ok' for x in r['econsist'].values()) for v in FL.values() for r in v)
chk('运行次数', SG, None, (runs['G_tune1'] + runs['G_tune2'], runs['G_confirm'], runs['G_formal'], bad) == (4800, 480, 4480, 0), (runs, bad), '全部 jsonl')
jm = max(abs(J(r['U'][a]) - r['J'][a]) for v in FL.values() for r in v for a in r['U'])
add('J 与逐节点断电率重算一致', '全部 jsonl', '<1e-12', '%.1e' % jm, 'raw U', ok=jm < 1e-12)
sd = {n: sorted({r['seed'] for r in v}) for n, v in FL.items()}
okS = sd['G_tune1'] == sd['G_tune2'] == list(range(91000, 91010)) and sd['G_confirm'] == list(range(91010, 91020)) and sd['G_formal'] == list(range(84000, 84080))
chk('种子段', SG, None, okS and len(FL['G_formal']) == len({(r['N'], r['rho_net'], r['seed']) for r in FL['G_formal']}) == 640, {n: (v[0], v[-1]) for n, v in sd.items()}, 'raw seed')
chk('正式种子（正文）', S7, None, okS, 80, 'raw seed')
sha = lambda n: hashlib.sha256(open(os.path.join(ROOT, 'preregistration', n), 'rb').read()).hexdigest()
h1, h2 = sha('PREREG_ADDENDUM_G_v1.md'), sha('PREREG_ADDENDUM_G_v1_附录.md')
add('两份冻结文件的 SHA-256', SG, '文件、论文、每行记录三者相同', (h1[:12], h2[:12]), '冻结文件', ok=all(r['prereg_sha256'] == h1 for v in FL.values() for r in v) and all(r['appendix_sha256'] == h2 for r in FL['G_formal']))
cs = {r['code_sha'] for v in FL.values() for r in v}
add('仿真代码版本', SG, 'a2a4f352f7ba', cs, 'raw code_sha', ok=cs == {'a2a4f352f7ba'})
rc = {r['cfg']['rect'] for r in FL['G_formal']}
chk('正式段整流', SG, None, rc == {'xiaoA'}, rc, 'raw cfg')
raw = {l.split()[1]: l.split()[0] for l in open(os.path.join(GO, 'logs', 'sha256_all.txt')) if len(l.split()) == 2}
hb = [n for n in FL if orig_sha(os.path.join(GO, 'out', n + '.jsonl')) != raw['out/%s.jsonl' % n]]
add('原始文件与运行机上的哈希一致', 'logs/sha256_all.txt', [], hb, '4 个 jsonl')

# ---------------------------------------------------------------- 选参
S, KW, AO = {}, {}, {}
for n, k in (('G_tune1', 72), ('G_tune2', 8)):
    v = FL[n]; assert len(v[0]['arms']) == k and all(r['arms'] == v[0]['arms'] for r in v)
    for a, _, kw in v[0]['arms']:
        KW[a] = kw; S[a] = sum(np.mean([J(r['U'][a]) for r in v if (r['N'], r['rho_net']) == CE[c]]) for c in HI); AO[a] = n
want = lambda kw, **q: all(kw.get(k) == x for k, x in q.items())
org = [a for a, k in KW.items() if want(k, c=.5, M=4, m=1, L=0, D=0, B='B0', Q=1e6)]; assert len(org) == 1; org = org[0]
s1 = {a: v for a, v in S.items() if AO[a] == 'G_tune1'}; p1, p2 = min(s1, key=s1.get), min(S, key=S.get)
pc = lambda a, nd=1: f(100 * (S[a] / S[org] - 1), nd)
ties = [a for a in S if S[a] <= 1.001 * S[p2]]
chk('配置数 72 + 8', SG, None, (len(s1), len(S) - len(s1)) == (72, 8) and sum(k['m'] == 16 for k in KW.values()) == 1, (len(s1), len(S)), 'G_tune arms')
chk('选中', SG, None,
    want(KW[p1], m=4, B='B1', L=0, D=0, c=.5, M=4) and want(KW[p2], m=16, B='B1', L=0, D=0, c=.5, M=4, Q=1e6) and ties == [p2], (p1, p2, ties), 'G_tune1/2 U')
chk('没有并列', SG, None, ties == [p2] and [a for a in s1 if s1[a] <= 1.001 * s1[p1]] == [p1], ties, 'G_tune U')
chk('m=16 是网格最大值', SG, None, max(k['m'] for k in KW.values()) == 16 == KW[p2]['m'], 16, 'G_tune arms')
lp = min(100 * (S[a] / S[org] - 1) for a in S if KW[a]['L'] == 1)
chk('规划里算溢出至少变差多少', SG, None, 37 <= lp < 38, lp, 'G_tune U')
dbt = [(a, b) for a in S for b in S if KW[a]['L'] == 0 == KW[b]['L'] and KW[a]['D'] == 1 and KW[b]['D'] == 0 and {k: v for k, v in KW[a].items() if k != 'D'} == {k: v for k, v in KW[b].items() if k != 'D'}]
chk('只在欠账里算溢出从未给出最好版本', SG, None, KW[p1]['D'] == KW[p2]['D'] == 0 and min(S[a] for a in S if KW[a]['D'] == 1 and KW[a]['L'] == 0) > S[p1], len(dbt), 'G_tune U')
t1, t2 = tabs('supp/figs/tab_s_tuneG_fluid.tex')
BM = {'none': dict(B='B0'), 'half beam': dict(B='B1'), 'band 0.2': dict(B='B2', b=.2), 'band 0.5': dict(B='B2', b=.5), '$\\beta=3$': dict(B='B3', beta=3.), '$\\beta=30$': dict(B='B3', beta=30.), '$\\beta=300$': dict(B='B3', beta=300.)}
seen, miss = [], []
def cell(txt, **q):
    a = [i for i, k in KW.items() if want(k, **q)]
    if not txt: miss.extend(a); return
    v = num(re.sub(r'\\textbf|\\underline|\{|\}|\^\\ast|\$\$', '', txt))
    if len(a) != 1 or abs(v[0] - 100 * (S[a[0]] / S[org] - 1)) > .0501 or ('textbf' in txt) != (a[0] == p2) or ('underline' in txt) != (a[0] == p1) or ('ast' in txt) != (a[0] == org): miss.append((q, txt, a))
    seen.extend(a)
for i, r in enumerate(t1):
    for j, c in enumerate(r[1:]): cell(c, c=.5, M=4, m=(0, 1, 4)[j % 3], L=(0, 1, 0, 1)[j // 3], D=(0, 0, 1, 1)[j // 3], Q=1e6 if i < 7 else 0., **BM[r[0]])
for r in t2:
    for j, c in enumerate(r[1:]): cell(c, c=(.125, .25, .5, 1., .5)[j], M=int(r[0].split()[0]), m=4 if j < 4 else 16, L=0, D=0, B='B1', Q=1e6)
add('网格表逐格（按参数定位，含加粗、下划线、星号、空格）', 'tab_s_tuneG_fluid', '80 个配置各一格，0 不符', '%d 个配置各一格，%d 不符 %s' % (len(set(seen)), len(miss), miss[:3]), 'G_tune1/2 U', ok=len(set(seen)) == 80 and not miss)

# ---------------------------------------------------------------- 确认、采用
C = FL['G_confirm']; Z = lambda a, lab: sum(np.mean([J(r['U'][a]) for r in C if (r['N'], r['rho_net']) == CE[c] and r['label'] == lab]) for c in HI)
W = {a: (Z(a, 'lin'), Z(a, 'A')) for a in ('fluid_def', 'fluid_defS', 'fluid_sel')}
tab('确认表', 'tab_s_tuneG_confirm', [v for r in tabs('supp/figs/tab_s_tuneG_confirm.tex')[0] for c in r[1:] for v in num(re.sub(r'\\textbf|[{}]', '', c))], [x for a in W for x in (*W[a], sum(W[a]))], 4, 'G_confirm U')
kc = {a[0]: a[2] for a in C[0]['arms']}
F = FL['G_formal']; kf = {a[0]: a[2] for a in F[0]['arms']}
core = lambda k: {x: k.get(x) for x in ('c', 'M', 'm', 'L', 'D', 'B', 'Q')}
chk('采用新选版', SG, None, min(W, key=lambda a: sum(W[a])) == 'fluid_sel' and core(kf['fluid_adopt']) == core(KW[p2]) == core(kc['fluid_sel']) and all(r['arms'] == F[0]['arms'] for r in F), core(kf['fluid_adopt']), 'G_confirm U、G_formal arms')
FF = load(os.path.join(ROOT, 'results', 'addendum_F', 'out', 'F_formal.jsonl')); ka = {a[0]: a for a in FF[0]['arms']}; kg = {a[0]: a for a in F[0]['arms']}
chk('三个方法沿用补充 F 的采用版', SG, None, all(kg[m + '_F'][1:] == ka[m + '_adopt'][1:] for m in ('soc02', 'greedy', 'gpred')) and kg['pdws'][1:] == ka['pdws'][1:] and kg['dws0'][1:] == ka['dws0'][1:], [kg[m + '_F'][2] for m in ('soc02', 'greedy', 'gpred')], 'G_formal、F_formal arms')

# ---------------------------------------------------------------- 正式段：8 项检验，合并 128 项
ARM = list(F[0]['U']); LA = (0, .25, .5, .75, 1)
Um = {(a, k): np.full((80, 8), np.nan) for a in ARM for k in 'mx'}
for r in F:
    for a, u in r['U'].items():
        i, c = r['seed'] - 84000, CE.index((r['N'], r['rho_net'])); Um[a, 'm'][i, c], Um[a, 'x'][i, c] = sum(u) / len(u), max(u)
assert not any(np.isnan(v).any() for v in Um.values())
ML = lambda a, l=.5: (1 - l) * Um[a, 'm'] + l * Um[a, 'x']
M = {a: ML(a) for a in ARM}
def pv(d): d = np.where(np.abs(d) < 1e-12, 0, d); return float(wilcoxon(d, zero_method='wilcox', method='auto').pvalue) if d.any() else 1.
def hl(d): i, j = np.triu_indices(len(d)); return float(np.median((d[i] + d[j]) / 2))
def holm(p):
    o = np.argsort(p, kind='stable'); out = np.empty(len(p)); c = 0
    for i, k in enumerate(o): c = max(c, min(1, (len(p) - i) * p[k])); out[k] = c
    return out
def tier(ph, m, h):
    if ph > .05: return 'nd'
    assert m * h > 0
    return ('win' if m >= .01 else 'mwin') if m > 0 else ('loss' if m <= -.01 else 'mloss')
IX = np.random.default_rng(0).integers(0, 80, (10000, 80)); q = lambda x: np.percentile(x, [2.5, 97.5])
T = []
for c in range(8):
    d = M['fluid_adopt'][:, c] - M['pdws'][:, c]
    T.append(dict(d=d.mean(), hl=hl(d), ci=q(d[IX].mean(1)), p=pv(d), w=[int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())]))
with contextlib.redirect_stdout(io.StringIO()):
    A = runpy.run_path(os.path.join(HERE, 'a11_addendum_F.py'))
p96, T24 = A['p96'], A['T']; h8 = holm([t['p'] for t in T]); hj = holm([x[3] for x in p96] + [t['p'] for t in T24] + [t['p'] for t in T])
for t, a, b in zip(T, h8, hj[120:]): t.update(ph=a, pj=b, t=tier(a, t['d'], t['hl']))
gt = G['tests']
add('8 项检验与 G.json 一致', 'G.json tests', '均差、HL、区间、p、Holm、胜平负', '最大差 %.1e' % max(max(abs(t['d'] - x['mean']), abs(t['hl'] - x['hl']), abs(t['ci'][0] - x['ci'][0]), abs(t['ci'][1] - x['ci'][1]), abs(t['p'] / x['p'] - 1), abs(t['ph'] / x['p_holm'] - 1)) for t, x in zip(T, gt)), 'G_formal U',
    ok=all((x['N'], x['rho']) == CE[i] and abs(t['d'] - x['mean']) < 1e-12 and abs(t['hl'] - x['hl']) < 1e-12 and np.allclose(t['ci'], x['ci'], atol=2e-4) and abs(t['p'] / x['p'] - 1) < 1e-6 and abs(t['ph'] / x['p_holm'] - 1) < 1e-6 and t['w'] == x['wtl'] for i, (t, x) in enumerate(zip(T, gt))))
gc = [x['p_holm_all'] for x in G['combined']]  # G.json 的排列次序与 a10 不同，前 96 项按检验族内排序后比较
add('128 项合并 Holm 与 G.json 一致', 'G.json combined', 128, len(hj), '96（a10）+24（a11）+8', ok=len(hj) == 128 and np.allclose(hj[96:], gc[96:], rtol=1e-6) and all(np.allclose(np.sort([h for h, x in zip(hj, p96) if x[0] == k]), np.sort([g for g, x in zip(gc, G['combined']) if x['family'] == m]), rtol=1e-6) for k, m in (('cost', 'FX1a'), ('equal', 'FX1b'), ('tuned', 'FX2'))))
tr = tabs('supp/figs/tab_s_tunedG_tests.tex')[0]
add('8 项表：格、胜/平/负、判档', 'tab_s_tunedG_tests', 8, sum(r[0] == '%d/%.1f' % CE[i] and [int(x) for x in r[1].split('/')] == t['w'] and r[8] == '$\\bullet$\\,win' and t['t'] == 'win' for i, (r, t) in enumerate(zip(tr, T))))
tab('8 项表：均差、HL', 'tab_s_tunedG_tests', [num(r[i])[0] for r in tr for i in (2, 3)], [v for t in T for v in (t['d'], t['hl'])], 5)
tab('8 项表：区间', 'tab_s_tunedG_tests', [v for r in tr for v in num(r[4])], [v for x in gt for v in x['ci']], 4, 'G.json')
pm = max(abs(num(r[i])[0] / t[k] - 1) for r, t in zip(tr, T) for i, k in ((5, 'p'), (6, 'ph'), (7, 'pj')))
add('8 项表：三列 p', 'tab_s_tunedG_tests', '24 格相对误差<6%', '%.3f' % pm, ok=pm < .06)
allwin = all(t['t'] == 'win' and t['pj'] <= .05 for t in T); lo, hi = min(t['d'] for t in T), max(t['d'] for t in T)
chk('对 Fluid-RS 八格全胜（补充）', SG, None, allwin, (lo, hi))
for n, fr in ((S7, None), (IN, None), (S7, None)): chk('对 Fluid-RS 八格全胜', n, None, allwin, allwin)
P = {r: [i for i in range(8) if CE[i][1] == r] for r in (.9, 1.0, 1.1, 1.2)}
okr = [r for r in P if all(t['t'] in ('win', 'mwin') and t['tj'] in ('win', 'mwin') for t in T24 if t['c'] in P[r]) and all(T[c]['t'] in ('win', 'mwin') and T[c]['pj'] <= .05 for c in P[r])]
for n, fr in ((AB, None), (IN, None), (S7, None), (CO, None), (SG, None)):
    chk('对四个对照只有 ρ=1.2 成立', n, None, okr == [1.2] and all(t['t'] == 'win' for t in T24 if t['c'] in P[1.2]), okr, '24+8 项，128 项 Holm')
nf = lambda k, r: [(t['o'], CE[t['c']][0]) for t in T24 if t['t'] == k and CE[t['c']][1] == r]
chk('不成立的格逐个点名（补充）', SG, None,
    nf('nd', 1.1) == [('Greedy', 9)] and nf('mloss', 1.1) == [] and nf('nd', 1.0) == [('SoC-0.2', 9), ('Greedy-P', 9)] and nf('mloss', 1.0) == [('Greedy', 9)] and nf('nd', .9) == [('SoC-0.2', 9), ('Greedy', 16)] and nf('mloss', .9) == [('Greedy', 9), ('Greedy-P', 9)], '同', 'F_formal U（a11 的 24 项）')
hf = np.concatenate([holm([x[3] for x in p96 if x[0] == k]) for k in ('cost', 'equal', 'tuned')]); lost = [p96[i][:3] for i in range(96) if hf[i] <= .05 < hj[i]]
chg = [t for t, a in zip(T24, hj[96:120]) if tier(a, t['d'], t['hl']) != t['t']]
chk('合并 128 项：哪些变、哪些不变', SG, None, not chg and lost == A['lost'] and len(lost) == 2 and allwin, lost, '128 项 Holm')
for n, fr in ((S6, None), (S7, None), (SU, None), (SF, None)): chk('128 项口径', n, None, len(lost) == 2 and not chg, len(hj), '128 项 Holm')

# ---------------------------------------------------------------- 相对降幅
O4 = (('soc02_F', 'SoC-0.2'), ('greedy_F', 'Greedy'), ('gpred_F', 'Greedy-P'), ('fluid_adopt', 'Fluid-RS'))
GR = (HI, [2, 3, 6, 7], [1, 5], [0, 4]); LB = ('ρ≥1.0 六格', 'ρ≥1.1 四格', 'ρ=1.0 两格', 'ρ=0.9 两格')
def red(a, b, ix, l=.5):
    x, y = ML(a, l)[:, ix].sum(1), ML(b, l)[:, ix].sum(1); return 100 * (1 - x.sum() / y.sum()), *(100 * q(1 - x[IX].sum(1) / y[IX].sum(1)))
EG = {(x['cells'], x['o']): x for x in G['estimates']}; js = lambda x: (100 * x['r'], 100 * x['ci'][0], 100 * x['ci'][1])
ks = [k for k in dict.fromkeys(x['cells'] for x in G['estimates'])]; assert len(ks) == 12
ixs = list(GR) + [[c] for c in range(8)]; order = [k for k in ks if '格' in k] + [k for k in ks if '格' not in k]
def close(a, b, tol): return all(abs(x - y) <= t for x, y, t in zip(a, b, (1e-9, tol, tol)))
mm = [(k, nm, red('pdws', a, ix), js(EG[k, nm])) for k, ix in zip(order, ixs) for a, nm in O4]
add('48 个降幅与区间同 G.json', 'G.json estimates', '点估计 <1e-9，区间 <0.3 点', '最大区间差 %.3f 点' % max(max(abs(x[1] - y[1]), abs(x[2] - y[2])) for _, _, x, y in mm), ok=all(close(x, y, .3) for _, _, x, y in mm))
stg = [min(O4, key=lambda o: M[o[0]][:, ix].sum())[1] for ix in ixs]
add('四者中最强：四组、八格都是 Greedy', 'tab_s_tunedG_reduction', ['Greedy'], sorted(set(stg)), ok=set(stg) == {'Greedy'} and 'Greedy Is the Strongest of the Four in Every Row' in tex('supp/figs/tab_s_tunedG_reduction.tex') and all(EG[k, '四者中最强']['which'] == 'greedy' and js(EG[k, '四者中最强']) == js(EG[k, 'Greedy']) for k in ks))
rt = tabs('supp/figs/tab_s_tunedG_reduction.tex')[0]
tab('降幅表', 'tab_s_tunedG_reduction', [v for r in rt for c in r[1:] for v in num(c)], [v for _, _, _, y in mm for v in y], 2, 'G.json（上一条已对原始数据）')
g4 = [js(EG[k, 'Greedy']) for k in order[:4]]; fl = js(EG[order[0], 'Fluid-RS'])
t3 = lambda x, nd=1: tuple(f(v, nd) for v in x); neg = lambda s: '$%s$' % s if s.startswith('-') else s
r0 = t3(g4[0]); iv = '[%s, %s]' % tuple(map(neg, r0[1:]))
chk('主要数字（摘要）', AB, None, r0 == ('9.3', '8.1', '10.6'), r0)
chk('主要数字（引言）', IN, None, None, r0)
chk('主要数字（结论）', CO, None, None, r0)
chk('主要数字（讨论）', DI, None, g4[3][2] < 0, (r0[0], g4[3][0]))
chk('主要数字（正文）', S7, None, None, r0)
a, b, c = t3(g4[1]), t3(g4[2]), t3(g4[3])
chk('分组 r（正文）', S7, None, g4[2][1] < 0 < g4[2][2] and g4[3][2] < 0, (a, b, c))
chk('Fluid-RS 采用版的 r（正文）', S7, None, None, fl)
s2 = lambda x: tuple(map(neg, t3(x, 2)))
a, b, c = s2(g4[1]), s2(g4[2]), t3(g4[3], 2)
chk('分组 r（补充）', SG, None, None, (a, b, c))
gJ = M['greedy_F'].mean(0); sh = 100 * gJ[GR[1]].sum() / gJ[HI].sum()
for n, fr in ((S7, None), (SG, None)): chk('大 J 格的占比', n, None, None, sh)
up = 100 * (M['pdws'][:, 1].sum() / M['greedy_F'][:, 1].sum() - 1); up0 = 100 * (M['pdws'][:, 0].sum() / M['greedy_F'][:, 0].sum() - 1)
chk('N=9、ρ=1.0 新一批种子上高多少（正文）', S7, None, None, up)
chk('N=9、ρ≤1.0 高多少（补充）', SG, None, None, (up0, up))

# ---------------------------------------------------------------- 只描述
DP = (('pdws', 'soc02_F'), ('pdws', 'greedy_F'), ('pdws', 'gpred_F'), ('pdws', 'fluid_def'), ('dws0', 'fluid_adopt'), ('fluid_adopt', 'fluid_def'), ('pdws', 'dws0'))
DS = {(x['a'], x['b']): x for x in G['describe']}; dg = {p: [js(v) for v in DS[p]['groups']] for p in DP}
add('描述比较与 G.json 一致', 'G.json describe', '均差 <1e-12，r <1e-9，区间 <0.35 点', len(DP), ok=all(np.allclose((M[b] - M[a]).mean(0), [c['mean'] for c in DS[a, b]['cells']], atol=1e-12) and all(close(red(a, b, ix), y, .35) for ix, y in zip(GR, dg[a, b])) for a, b in DP))
tab('描述表：均差', 'tab_s_tunedG_desc_d', [num(c)[0] for r in tabs('supp/figs/tab_s_tunedG_desc_d.tex')[0] for c in r[1:]], [v for a, b in DP for v in (M[b] - M[a]).mean(0)], 5)
tab('描述表：降幅', 'tab_s_tunedG_desc_r', [v for r in tabs('supp/figs/tab_s_tunedG_desc_r.tex')[0] for c in r[1:] for v in num(c)], [v for p in DP for y in dg[p] for v in y], 2, 'G.json（上一条已对原始数据）')
v = dg['fluid_adopt', 'fluid_def'][0]; w = dg['pdws', 'fluid_def'][0]; x = dg['dws0', 'fluid_adopt'][0]
chk('描述 (ii)(iii)', SG, None, None, (v, w, x))
y = dg['pdws', 'dws0']; md = 100 * abs((M['pdws'] - M['dws0']).mean(0)).max(); fl3 = lambda x, nd: (f(-x[0], nd), f(-x[2], nd), f(-x[1], nd))
chk('描述 (iv)：对变体（补充）', SG, None, None, (y, md))
chk('对变体（正文）', S7, None, y[2][2] < 0 and y[3][2] < 0, y)
for n, fr in ((S7, None), (CO, None), (AB, None)): chk('变体差距 0.5 点以内', n, None, md < .5, md)
MF = {a: np.full((80, 8), np.nan) for a in ('pdws', 'soc02_adopt', 'greedy_adopt', 'gpred_adopt')}
for r in FF:
    for a in MF: MF[a][r['seed'] - 83000, CE.index((r['N'], r['rho_net']))] = J(r['U'][a])
I1, I2 = np.random.default_rng(1).integers(0, 80, (2, 10000, 80)); bt = []
for (a, nm), o in zip(O4[:3], ('soc02_adopt', 'greedy_adopt', 'gpred_adopt')):
    h = lambda m, x, z, I: 1 - m[x][:, HI].sum(1)[I].sum(-1) / m[z][:, HI].sum(1)[I].sum(-1)
    e = np.arange(80); rF, rG = h(MF, 'pdws', o, e), h(M, 'pdws', a, e)
    bt.append((100 * rF, 100 * rG, 100 * (rG - rF), *(100 * q(h(M, 'pdws', a, I2) - h(MF, 'pdws', o, I1)))))
jb = [(100 * x['r_F'], 100 * x['r_G'], 100 * x['diff'], 100 * x['ci'][0], 100 * x['ci'][1]) for x in G['two_batches']]
add('两批差与 G.json 一致', 'G.json two_batches', '点 <1e-9，区间 <0.15 点', '%.3f' % max(abs(a - b) for x, y in zip(bt, jb) for a, b in zip(x[3:], y[3:])), 'F_formal、G_formal U', ok=all(np.allclose(x[:3], y[:3], atol=1e-9) and np.allclose(x[3:], y[3:], atol=.15) for x, y in zip(bt, jb)))
tab('两批差表', 'tab_s_tunedG_batches', [v for r in tabs('supp/figs/tab_s_tunedG_batches.tex')[0] for c in r[1:] for v in num(c)], [v for x in jb for v in x], 2, 'G.json')
chk('两批差（补充正文）', SG, None, all(x[3] < 0 < x[4] for x in jb), [x[2:] for x in jb], 'F_formal、G_formal U')

# ---------------------------------------------------------------- 平均/最大断电率、权重 λ
OA = ['pdws', 'dws0', 'soc02_F', 'greedy_F', 'gpred_F', 'fluid_adopt', 'fluid_def']; tl = tabs('supp/figs/tab_s_tunedG_lambda.tex')
OU = {(x['arm'], x['N'], x['rho']): x for x in G['outage']}
add('断电率与 G.json 一致', 'G.json outage', 56, sum(abs(Um[a, k][:, i].mean() - OU[(a, *c)][n]) < 1e-12 for a in OA for i, c in enumerate(CE) for k, n in (('m', 'U_mean'), ('x', 'U_max'))) // 2)
tab('平均/最大断电率表', 'tab_s_tunedG_lambda', [float(c) for r in tl[0] for c in r[1:]], [100 * Um[a, k][:, c].mean() for k in 'mx' for a in OA for c in range(8)], 2)
LM = {(x['o'], x['lam']): js(x) for x in G['lam']}
add('λ 表与 G.json 一致', 'G.json lam', '点 <1e-9，区间 <0.35 点', 20, ok=all(close(red('pdws', a, HI, l), LM[nm, l], .35) for a, nm in O4 for l in LA))
tab('降幅随 λ 表', 'tab_s_tunedG_lambda', [v for r in tl[1] for c in r[1:] for v in num(c)], [v for _, nm in O4 for l in LA for v in LM[nm, l]], 1, 'G.json（上一条已对原始数据）')
lg = [LM['Greedy', l] for l in LA]; g1 = [f(x[0], 1) for x in lg]
chk('降幅随 λ（正文）', S7, None, lg[1][1] < 0 < lg[1][2], lg)
chk('λ=0（讨论）', DI, None, None, g1[0])
fr = [LM['Fluid-RS', l][0] for l in LA]
chk('λ（补充）', SG, None, min(fr) > 0, (g1, fr))
up = {nm: [CE[c] for c in range(8) if Um['pdws', 'm'][:, c].mean() > Um[a, 'm'][:, c].mean()] for a, nm in O4}
dn = {nm: [CE[c] for c in range(8) if Um['pdws', 'x'][:, c].mean() < Um[a, 'x'][:, c].mean()] for a, nm in O4}
o1 = up['Fluid-RS'] == [] and len(dn['Fluid-RS']) == 8; o2 = up['Greedy'] == CE; o3 = [c for c in CE if c not in dn['Greedy']] == [(9, 1.0)]
o4 = up['SoC-0.2'] == CE and [c for c in CE if c not in up['Greedy-P']] == [(9, 1.1), (9, 1.2)] and len(dn['SoC-0.2']) == len(dn['Greedy-P']) == 8
chk('平均/最大断电谁高谁低（正文）', S7, None, o1 and o2 and o3, (up, dn))
chk('平均/最大断电谁高谁低（补充）', SG, None, o1 and o2 and o3 and o4, (up, dn))
for n, t in ((AB, None), (IN, None), (DI, None), (CO, None)):
    chk('增益只在最差节点、平均断电更高', n, None, o2 and (Um['greedy_F', 'x'] - Um['pdws', 'x'])[:, HI].sum() > 0, up['Greedy'])

UF = {m: np.full((80, 8), np.nan) for m in ('soc02', 'greedy', 'gpred', 'pdws')}
for r in FF:
    for m in UF:
        v = r['U'][m if m == 'pdws' else m + '_adopt']; UF[m][r['seed'] - 83000, CE.index((r['N'], r['rho_net']))] = sum(v) / len(v)
low = [[CE[c] for c in range(8) if A_[c] < B_[c]] for A_, B_ in ((UF['soc02'].mean(0), UF['greedy'].mean(0)), (Um['soc02_F', 'm'].mean(0), Um['greedy_F', 'm'].mean(0)))]
gm = all(min(('soc02_F', 'greedy_F', 'gpred_F', 'fluid_adopt', 'pdws', 'dws0'), key=lambda a: Um[a, 'm'][:, c].mean()) == ('soc02_F' if CE[c][1] == 1.2 else 'greedy_F') for c in range(8))
chk('只看平均断电：ρ=1.2 时 SoC-0.2 更低，其余 Greedy 最低（讨论）', DI, None, low == [[(9, 1.2), (16, 1.2)]] * 2 and gm, low, 'F_formal、G_formal U')

mt = [[c.strip() for c in l.split('\\\\')[0].split('&')] for l in tex('figs/tab_spill.tex').split('\n') if ' & ' in l]; tp = tex('figs/tab_spill.tex')
tab('正文小表：Fluid-RS 均差', 'figs/tab_spill', [num(c.split('\\,')[0])[0] for c in mt[4][1:]], [t['d'] for t in T], 4)
add('正文小表：Fluid-RS 判档', 'figs/tab_spill', 8, sum(c.endswith('$\\bullet$') and t['t'] == 'win' for c, t in zip(mt[4][1:], T)))
tab('正文小表：对四者中最强者的 r', 'figs/tab_spill', [num(c)[0] for c in mt[5][1:]], [min(red('pdws', a, [c])[0] for a, _ in O4) for c in range(8)], 1)
i1, i2 = tp.index('Seeds 83000--83079, tuned and counting spillover'), tp.index('Seeds 84000--84079')
add('正文小表：两批种子分组标明', 'figs/tab_spill', '三行归前一批，两行归后一批', '是', '表结构', ok=i1 < tp.index(', SoC-0.2') < tp.index(', Greedy-P') < i2 < tp.index('Fluid-RS, retuned') < tp.index('strongest of the four'))

ap = open(os.path.join(ROOT, 'preregistration', 'PREREG_ADDENDUM_G_v1_附录.md'), encoding='utf-8').read()
chk('冻结前看过开发段并粗估', SG, None, all(x in ap for x in ('约 29%、对原版约 32%、对 Greedy 采用版约 10%', 'ρ=1.0 约 40%、44%、2%', 'ρ=0.9 约 47%、55%、−1%')), '附录开头', '附录 v1')
chk('披露：我们加的部件、目标没调', S7, None, core(kf['fluid_adopt'])['m'] == 16 and core(kf['fluid_adopt'])['L'] == core(kf['fluid_adopt'])['D'] == 0 and core(kf['fluid_adopt'])['B'] == 'B1', core(kf['fluid_adopt']), 'G_formal arms')
R.dump(os.path.join(HERE, 'a12_out.json'))
print('补充 G 核对 %d 项；%d 项不符' % (len(R.items), sum(not i['ok'] for i in R.items)))
