"""补充 H（十个非理想条件与规模下对四个调好的方法）写进论文的数字的独立核对：只读 results/addendum_H/out/*.jsonl 原始输出、
冻结文件、复现日志和 H.json；不调用 figs/、supp/figs/ 下脚本。J、平均与最大断电率从逐节点断电率重算，
再与 H.json 和论文逐项比较。合并 168 项里前 128 个 p 值由 a10、a11、a12 从原始数据重算后取用。"""
import sys, os, re, json, io, contextlib, hashlib, runpy, collections
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import Rec, f, ROOT, orig_sha
PAPER = os.path.dirname(HERE); HO = os.path.join(ROOT, 'results', 'addendum_H')
R = Rec(); _t = {}
def tex(n):
    if n not in _t: _t[n] = open(os.path.join(PAPER, n), encoding='utf-8').read()
    return _t[n]
def chk(what, loc, _, cond=None, val='', src='H_cond、H_scale U'):
    """公开版:只记录由原始输出重算的值和判断条件;与论文正文文字的比对已去掉(正文不在本仓库)。cond 为 None 表示只列重算值,不判。"""
    R.add('H', what, loc, '', val, src, ok=True if cond is None else bool(cond), note='(只列重算值)' if cond is None else '')
def add(what, where, a, b, src='H_cond、H_scale U', ok=None): R.add('H', what, where, a, b, src, ok=(a == b) if ok is None else bool(ok))
load = lambda p: [json.loads(l) for l in open(p)]
num = lambda x: [float(v) for v in re.findall(r'[+-]?\d+\.?\d*(?:e[+-]?\d+)?', x.replace('$-$', '-').replace('+$', '+'))]
def cells(l): return [c.strip() for c in re.sub(r'\\\\\*?$', '', l.strip()).split('&')]
def tabs(name):
    """每张表的数据行：取含 & 的行，去掉表头（到 \\endfirsthead 或第一个 \\midrule 为止）。"""
    out = []; s = tex(name)
    if 'longtable' in s:
        b = s.split('\\bottomrule\\endlastfoot')[1].split('\\end{longtable}')[0]; return [[cells(l) for l in b.split('\n') if '&' in l]]
    for b in s.split('\\toprule')[1:]:
        b = b[:b.index('\\bottomrule')]; out.append([cells(l) for l in b.split('\\midrule', 1)[1].split('\n') if ' & ' in l])
    return out
def tab(what, name, got, want, nd, src='H_cond、H_scale U'):
    bad = [(g, w) for g, w in zip(got, want) if abs(g - w) > .5 * 10 ** -nd + 1e-9]
    R.add('H', what, name, '%d 格' % len(got), '%d 格，不符 %s' % (len(want), bad[:4]), src, ok=len(got) == len(want) > 0 and not bad)
AB, IN, S6, S7, DI, CO = 'sec_abstract.tex', 'sec1_intro.tex', 'sec6_setup.tex', 'sec7_results.tex', 'sec8_discussion.tex', 'sec9_conclusion.tex'
SH, SG, SF, SU, SD = ['supp/' + x for x in ('sec_addendum_H.tex', 'sec_addendum_G.tex', 'sec_addendum_F.tex', 'sec_addendum.tex', 'sec_deviations.tex')]
SR, MT = 'supp/figs/sec_results.tex', 'figs/tab_tuned_cond.tex'; T_ = lambda k: 'supp/figs/tab_s_cond_%s.tex' % k
H = json.load(open(os.path.join(HO, 'report', 'H.json')))

# ---------------------------------------------------------------- 完整性、冻结
FL = {n: load(os.path.join(HO, 'out', n + '.jsonl')) for n in ('H_cond', 'H_scale')}; A_ = FL['H_cond'] + FL['H_scale']
M8 = [(n, k, r) for n, k in ((9, 20), (16, 40)) for r in (.9, 1., 1.1, 1.2)]
CD = {0: ('A', M8), 1: ('pos0.2', M8), 2: ('ph20', M8), 3: ('fail10', M8), 4: ('gerr3', M8), 5: ('rice-4.3', M8), 6: ('thr_obs', M8)}
for i, nk in enumerate(((4, 9), (25, 55), (16, 24), (16, 64))): CD[7 + i] = ('A', [(*nk, 1.), (*nk, 1.2)])
NC = ['Nominal model (not tested)', 'Position error, 0.2~m', 'Phase error, $20^\\circ$', 'Element failure, 10\\%', 'Gain mismatch, 3~dB', 'Rician fading, $-4.3$~dB', 'Restart, reporting errors', '$N=4$, $K=9$', '$N=25$, $K=55$', '$N=16$, $K=24$', '$N=16$, $K=64$']
O4 = (('soc02_F', 'SoC-0.2', 'soc02'), ('greedy_F', 'Greedy', 'greedy'), ('gpred_F', 'Greedy-P', 'gpred'), ('fluid_G', 'Fluid-RS', 'fluid')); ARM = ['pdws', 'dws0'] + [o[0] for o in O4]
want = {(CD[i][0], *c, s) for i in CD for c in CD[i][1] for s in range(85000, 85040)}
got = collections.Counter((r['label'], r['N'], r['K'], r['rho_net'], r['seed']) for r in A_)
nr = sum(len(r['U']) for r in A_); bad = sum(bool(r['err']) or set(r['consist'].values()) != {'ok'} or set(r['econsist'].values()) != {'ok'} or set(r['U']) != set(ARM) for r in A_)
chk('2,560 个实例、15,360 次运行、没有失败、种子齐', SH, None, set(got) == want and set(got.values()) == {1} and (len(A_), nr, bad) == (2560, 15360, 0), (len(A_), nr, bad), 'raw')
chk('种子段', SH, None, sorted({r['seed'] for r in A_}) == list(range(85000, 85040)), 40, 'raw seed')
J_ = lambda u: .5 * sum(u) / len(u) + .5 * max(u)
jm = max(abs(J_(r['U'][a]) - r['J'][a]) for r in A_ for a in ARM); add('J 与逐节点断电率重算一致', 'H_cond、H_scale', '<1e-12', '%.1e' % jm, 'raw U', ok=jm < 1e-12)
fh = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
h1, h2 = (fh(os.path.join(ROOT, 'preregistration', n)) for n in ('PREREG_ADDENDUM_H_v1.md', 'PREREG_ADDENDUM_H_v1_附录.md'))
add('两份冻结文件的 SHA-256', SH, '文件、论文、每行记录三者相同', (h1[:12], h2[:12]), '冻结文件', ok=all((r['prereg_sha256'], r['appendix_sha256']) == (h1, h2) for r in A_))
add('正式段都在冻结日之后', SH, '2026-12-31 起', min(r['t_start'] for r in A_), 'raw t_start', ok=min(r['t_start'] for r in A_) >= '2026-12-31')
raw = {l.split()[1]: l.split()[0] for l in open(os.path.join(HO, 'logs', 'sha256_all.txt')) if len(l.split()) == 2}
add('原始文件与运行机上的哈希一致', 'logs/sha256_all.txt', [], [n for n in FL if orig_sha(os.path.join(HO, 'out', n + '.jsonl')) != raw['out/%s.jsonl' % n]], '2 个 jsonl')
add('仿真代码版本、整流', 'raw', ({'a2a4f352f7ba'}, {'xiaoA'}), ({r['code_sha'] for r in A_}, {r['cfg']['rect'] for r in A_}), 'raw code_sha、cfg')
cf = {k: next(r['cfg'] for r in A_ if r['label'] == k) for k in ('A', 'pos0.2', 'ph20', 'fail10', 'gerr3', 'rice-4.3', 'thr_obs')}
def dif(k): return {x: v for x, v in cf[k].items() if v != cf['A'][x]}
same = all(r['cfg'] == cf[r['label']] for r in A_)
nn, ob = str(cf['thr_obs']['node']), str(cf['thr_obs']['obs'])
add('条件表与原始配置一致（各条件只改该改的一项）', 'tab:s-cond-list', '位置 0.2、相位 20、坏 10%、增益 3 dB、Rician −4.3、门槛+观测', {k: dif(k) for k in cf}, 'raw cfg',
    ok=same and dif('pos0.2') == {'pos_sigma': .2} and dif('gerr3') == {'gerr_db': 3.0} and set(dif('ph20')) == set(dif('fail10')) == {'arr'} and '20' in str(dif('ph20')) and '0.1' in str(dif('fail10')) and set(dif('rice-4.3')) == {'fade'} and '-4.3' in str(dif('rice-4.3')) and {'node', 'obs'} <= set(dif('thr_obs')))
chk('条件 6 的参数', SH, None, '0.08' in nn and all(x in ob for x in ('5', '0.05', '0.01')), (nn, ob), 'raw cfg')
GA = {a[0]: a[1:] for a in load(os.path.join(ROOT, 'results', 'addendum_G', 'out', 'G_formal.jsonl'))[0]['arms']}; HA = {a[0]: a[1:] for a in A_[0]['arms']}
chk('六个方法参数同补充 G、各实例相同', SH, None, all(r['arms'] == A_[0]['arms'] for r in A_) and all(HA[a] == GA[b] for a, b in (('pdws', 'pdws'), ('dws0', 'dws0'), ('soc02_F', 'soc02_F'), ('greedy_F', 'greedy_F'), ('gpred_F', 'gpred_F'), ('fluid_G', 'fluid_adopt'))), HA, 'raw arms')
lg = open(os.path.join(HO, 'logs', 'reg_1_main.txt')).read(); bl = [l for l in open(os.path.join(HO, 'logs', 'reg_4_blind.txt')) if '视图对' in l]
chk('逐位复现与遮真值检查', SH, None, all('小计 ' + x in lg for x in ('96/96', '192/192', '32/32')) and len(bl) == 64 and all(l.count('同/同') == 4 for l in bl), len(bl), 'logs/reg_1_main、reg_4_blind')

# ---------------------------------------------------------------- 40 项检验，合并 168 项
U = {(CD[i][0], *c, a): np.full((40, 2), np.nan) for i in CD for c in CD[i][1] for a in ARM}
for r in A_:
    for a in ARM: u = r['U'][a]; U[r['label'], r['N'], r['K'], r['rho_net'], a][r['seed'] - 85000] = sum(u) / len(u), max(u)
assert not any(np.isnan(v).any() for v in U.values())
def X(i, c, a, l=.5): v = U[(CD[i][0], *c, a)]; return (1 - l) * v[:, 0] + l * v[:, 1]
def pv(d): d = np.where(np.abs(d) < 1e-12, 0, d); return float(wilcoxon(d, zero_method='wilcox', method='auto').pvalue)
def hl(d): i, j = np.triu_indices(len(d)); return float(np.median((d[i] + d[j]) / 2))
def holm(p):
    o = np.argsort(p, kind='stable'); out = np.empty(len(p)); c = 0
    for i, k in enumerate(o): c = max(c, min(1, (len(p) - i) * p[k])); out[k] = c
    return out
def tier(ph, m, h):
    if ph > .05: return 'nd'
    assert m * h > 0
    return ('win' if m >= .01 else 'mwin') if m > 0 else ('loss' if m <= -.01 else 'mloss')
IX = np.random.default_rng(0).integers(0, 40, (10000, 40)); q = lambda x: np.percentile(x, [2.5, 97.5])
wtl = lambda d: [int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())]
def dd(i, a): return sum(X(i, c, a) - X(i, c, 'pdws') for c in CD[i][1]) / len(CD[i][1])
T = [dict(c=i, o=nm, d=(d := dd(i, a)).mean(), hl=hl(d), ci=q(d[IX].mean(1)), p=pv(d), w=wtl(d)) for i in range(1, 11) for a, nm, _ in O4]
with contextlib.redirect_stdout(io.StringIO()): G = runpy.run_path(os.path.join(HERE, 'a12_addendum_G.py'))
P128 = [x[3] for x in G['p96']] + [t['p'] for t in G['T24']] + [t['p'] for t in G['T']]; assert len(P128) == 128
h40 = holm([t['p'] for t in T]); h168 = holm(P128 + [t['p'] for t in T]); h128 = holm(P128)
for t, a, b in zip(T, h40, h168[128:]): t.update(ph=a, pj=b, t=tier(a, t['d'], t['hl']))
gt = H['tests']; md = max(max(abs(t['d'] - x['mean']), abs(t['hl'] - x['hl']), *abs(np.subtract(t['ci'], x['ci'])), abs(t['p'] / x['p'] - 1), abs(t['ph'] / x['p_holm'] - 1)) for t, x in zip(T, gt))
add('40 项检验与 H.json 一致', 'H.json tests', '均差、HL、区间、p、Holm、胜平负、判档', '最大差 %.1e' % md, ok=md < 1e-6 and all(t['w'] == x['wtl'] and {'胜': 'win', '小胜': 'mwin'}[x['tier']] == t['t'] for t, x in zip(T, gt)))
hc = H['combined']
add('168 项合并 Holm 与 H.json 一致', 'H.json combined', 168, len(h168), '128（a10–a12）+40', ok=len(hc) == 168 and np.allclose(h168[128:], [x['p_holm_all'] for x in hc[128:]], rtol=1e-6) and np.allclose(np.sort(h168), np.sort([x['p_holm_all'] for x in hc]), rtol=1e-5))
NT = [x for x in tabs(T_('tests'))[0]]
add('40 项表：条件、方法、胜/平/负、判档', T_('tests'), 40, sum((r[0] == NC[t['c']] if k % 4 == 0 else r[0] == '') and r[1] == t['o'] and [int(x) for x in r[2].split('/')] == t['w'] and r[9] == {'win': '$\\bullet$\\,win', 'mwin': '$\\circ$\\,m.\\ win'}[t['t']] for k, (r, t) in enumerate(zip(NT, T))))
tab('40 项表：均差、HL', T_('tests'), [num(r[i])[0] for r in NT for i in (3, 4)], [v for t in T for v in (t['d'], t['hl'])], 5)
tab('40 项表：区间', T_('tests'), [v for r in NT for v in num(r[5])], [v for t in T for v in t['ci']], 4)
pm = max(abs(num(r[i])[0] / t[k] - 1) for r, t in zip(NT, T) for i, k in ((6, 'p'), (7, 'ph'), (8, 'pj'))); add('40 项表：三列 p', T_('tests'), '120 格相对误差<6%', '%.3f' % pm, ok=pm < .06)
ct = collections.Counter(t['t'] for t in T); mw = [(t['c'], t['o']) for t in T if t['t'] == 'mwin']; c1 = ct == {'win': 38, 'mwin': 2} and mw == [(7, 'Greedy'), (7, 'Greedy-P')]
chk('38 胜、2 小胜、是哪两项（正文）', S7, None, c1, (ct, mw))
chk('38 胜、2 小胜、是哪两项（补充）', SH, None, c1, (ct, mw))
mx = max(T, key=lambda t: t['pj']); fam = np.concatenate([holm([x[3] for x in G['p96'] if x[0] == k]) for k in ('cost', 'equal', 'tuned')] + [holm([t['p'] for t in G['T24']]), holm([t['p'] for t in G['T']])])
ls = lambda h: [i for i in range(128) if fam[i] <= .05 < h[i]]
chk('168 项：40 项都显著、最大 p、前 128 项都不变', SH, None, all(t['pj'] <= .05 for t in T) and (mx['c'], mx['o']) == (4, 'Greedy') and ((h128 <= .05) == (h168[:128] <= .05)).all() and ls(h128) == ls(h168) and len(ls(h168)) == 2, (mx['pj'], ls(h168)), '168 项 Holm')
for n, fr in ((SU, None), (SF, None)): chk('前三节对 168 项的说法', n, None, ls(h168) == ls(h128), ls(h168), '168 项 Holm')
chk('检验数（正文第 6 节）', S6, None, len(h168) == 168, 168, '168 项')

# ---------------------------------------------------------------- 相对降幅
def red(i, cs, o, l=.5, IX=IX): x, y = (sum(X(i, c, a, l) for c in cs) for a in ('pdws', o)); return 100 * (1 - x.sum() / y.sum()), *(100 * q(1 - x[IX].sum(1) / y[IX].sum(1)))
gr = lambda i: [('全部格', CD[i][1])] + ([('ρ≥1.0', [c for c in CD[i][1] if c[2] >= 1]), ('ρ=0.9', [c for c in CD[i][1] if c[2] < 1])] if i < 7 else [])
RD = {(i, g, nm): red(i, cs, a) for i in CD for g, cs in gr(i) for a, nm, _ in O4}; BS = {(i, g): min(O4, key=lambda o: sum(X(i, c, o[0]).sum() for c in cs))[1] for i in CD for g, cs in gr(i)}
RV = {(i, g): red(i, cs, 'dws0') for i in CD for g, cs in gr(i)}; LA = (0, .25, .5, .75, 1); RL = {(i, nm, l): red(i, CD[i][1], a, l) for i in CD for a, nm in [o[:2] for o in O4] + [('dws0', 'V')] for l in LA}
EJ = {(x['cond'], x['cells'], x['kind'], x['which'], x['lam']): (100 * x['r'], 100 * x['ci'][0], 100 * x['ci'][1]) for x in H['estimates']}; kw = {nm: k for _, nm, k in O4}
pr = [(RD[i, g, nm], EJ[i, g, '对手', kw[nm], .5]) for i, g, nm in RD] + [(RV[k], EJ[(*k, '变体', 'dws0', .5)]) for k in RV] + [(RD[(*k, BS[k])], EJ[(*k, '最强', kw[BS[k]], .5)]) for k in BS] + [(RL[i, nm, l], EJ[i, '全部格', '换λ', kw.get(nm, 'dws0'), l]) for i, nm, l in RL if l != .5]
em = max(max(abs(np.subtract(a, b))) for a, b in pr); add('全部降幅、区间、最强者同 H.json', 'H.json estimates', '%d 条 <1e-9' % len(pr), '最大差 %.1e' % em, ok=em < 1e-9 and len(pr) == len(EJ) == 370)
t_ = tabs(T_('reduction'))[0]; ks = [(i, g) for i in CD for g, _ in gr(i)]
tab('降幅表', T_('reduction'), [v for r in t_ for c in r[2:] for v in num(re.sub(r'\\textbf|[{}]', '', c))], [v for k in ks for _, nm, _ in O4 for v in RD[(*k, nm)]], 2)
add('降幅表：行名、加粗者是最强', T_('reduction'), len(ks), sum(r[0] == (NC[k[0]].replace('Nominal model', 'Nominal') if k[1] == '全部格' else '') and [c.startswith('\\textbf') for c in r[2:]] == [nm == BS[k] for _, nm, _ in O4] and r[1] == {'全部格': 'all', 'ρ≥1.0': '$\\rhonet\\ge1.0$', 'ρ=0.9': '$\\rhonet=0.9$'}[k[1]] for r, k in zip(t_, ks)))
neg = lambda s: '$%s$' % s if s.startswith('-') else s
pt = lambda x, nd=2: '%s\\%% [%s, %s]' % (('$%s$' % f(x[0], nd) if x[0] < 0 else f(x[0], nd)), neg(f(x[1], nd)), neg(f(x[2], nd)))
iv = lambda x, nd=2: '[%s, %s]' % (neg(f(x[1], nd)), neg(f(x[2], nd))); pn = lambda x: '$%s\\%%$' % f(x[0], 2)
ga = {i: RD[i, '全部格', 'Greedy'] for i in range(1, 11)}; lo, hi_ = min(ga, key=lambda i: ga[i][0]), max(ga, key=lambda i: ga[i][0])
chk('最强者与范围（补充）', SH, None, (lo, hi_) == (4, 8) and all(BS[i, '全部格'] == 'Greedy' for i in range(1, 11)), (ga[lo], ga[hi_]))
pos = all(RD[i, 'ρ≥1.0', BS[i, 'ρ≥1.0']][1] > 0 for i in range(1, 7)); rb = RD[5, 'ρ=0.9', BS[5, 'ρ=0.9']]; rs = RD[6, 'ρ=0.9', BS[6, 'ρ=0.9']]; g9 = [i for i in range(1, 7) if RD[i, 'ρ=0.9', BS[i, 'ρ=0.9']][0] < 0]
c9 = g9 == [5, 6] and BS[5, 'ρ=0.9'] == BS[6, 'ρ=0.9'] == 'Greedy' and rb[2] < 0 and rs[1] < 0 < rs[2]
chk('ρ≥1.0 都为正、ρ=0.9 两个条件为负（补充）', SH, None, pos and c9, (rb, rs))
zs = [(i, nm) for i in range(1, 7) for g in ('全部格', 'ρ≥1.0', 'ρ=0.9') for _, nm, _ in O4 if RD[i, g, nm][1] <= 0 <= RD[i, g, nm][2] and (i, nm) != (6, 'Greedy')]
chk('其余含 0 的区间点全（补充）', SH, None, zs == [(5, 'Greedy-P'), (6, 'SoC-0.2'), (6, 'Greedy-P')], zs)
chk('ρ=0.9 两个条件（正文）', S7, None, c9, (rb, rs))
chk('ρ=0.9 两个条件（讨论的不利结果）', DI, None, c9, (rb, rs))
n0, n9 = RD[0, 'ρ≥1.0', 'Greedy'], RD[0, 'ρ=0.9', 'Greedy']
chk('第 0 项只描述、不替换 9.3%', SH, None, BS[0, 'ρ≥1.0'] == 'Greedy' and n9[1] < 0 < n9[2], (n0, n9))

# ---------------------------------------------------------------- P-DWS 更差的格、J 表、断电率表
SE = [(i, c) for i in CD for c in CD[i][1]]; mj = {(i, c, a): X(i, c, a).mean() for i, c in SE for a in ARM}; st = {(i, c): min(O4, key=lambda o: mj[i, c, o[0]]) for i, c in SE}
ws = [(i, c, st[i, c][1], mj[i, c, st[i, c][0]], mj[i, c, 'pdws']) for i, c in SE if i and mj[i, c, 'pdws'] > mj[i, c, st[i, c][0]]]; pc = [100 * (w[4] / w[3] - 1) for w in ws]
tw = tabs(T_('worse'))[0]
add('更差的格：逐行（条件、格、最强者）', T_('worse'), len(ws), sum(r[1] == '%d/%d/%.1f' % w[1] and r[2] == w[2] and r[0] in ('', NC[w[0]]) and (r[0] == '') == (k > 0 and ws[k - 1][0] == w[0]) for k, (r, w) in enumerate(zip(tw, ws))), ok=len(tw) == len(ws) == 12 and all(r[1] == '%d/%d/%.1f' % w[1] and r[2] == w[2] and (r[0] == '' if k and ws[k - 1][0] == w[0] else r[0] == NC[w[0]]) for k, (r, w) in enumerate(zip(tw, ws))))
tab('更差的格：两个 J', T_('worse'), [float(c) for r in tw for c in r[3:5]], [v for w in ws for v in w[3:5]], 4); tab('更差的格：高多少', T_('worse'), [num(r[5])[0] for r in tw], pc, 1)
rg = '0.2--20.8\\%'; ck = len(ws) == 12 and len(SE) - 8 == 56 and (f(min(pc), 1), f(max(pc), 1)) == ('0.2', '20.8')
chk('12/56 格更差（正文）', S7, None, ck, (len(ws), min(pc), max(pc)))
chk('12/56 格更差（讨论）', DI, None, ck, len(ws))
chk('12/56 格更差（补充）', SH, None, ck and [w[1] for w in ws if w[0] == 4] == [(16, 40, 1.), (16, 40, 1.1), (16, 40, 1.2)] and all(w[1][2] <= 1 for w in ws if w[0] != 4) and sum(w[0] != 4 for w in ws) == 9, [(w[0], w[1]) for w in ws])
LV = {(x['cond'], x['N'], x['K'], x['rho'], x['arm']): x for x in H['levels']}
add('384 组 J、平均、最大断电同 H.json', 'H.json levels', 384, sum(abs(X(i, c, a, l).mean() - LV[(i, *c, a)][k]) < 1e-12 for i, c in SE for a in ARM for l, k in ((.5, 'J'), (0, 'U_mean'), (1, 'U_max'))) // 3)
tj, tu = tabs(T_('J'))[0], tabs(T_('outage'))[0]; lb = [('' if c != CD[i][1][0] else NC[i], '%d/%d/%.1f' % c) for i, c in SE]
add('J 表、断电表：行名', 'tab_s_cond_J、outage', 128, sum((r[0], r[1]) == l for t in (tj, tu) for r, l in zip(t, lb)), ok=len(tj) == len(tu) == 64 and all((r[0], r[1]) == l for t in (tj, tu) for r, l in zip(t, lb)))
tab('J 表', T_('J'), [num(c)[0] for r in tj for c in (re.sub(r'\\textbf|[{}]', '', x) for x in r[2:8])], [mj[i, c, a] for i, c in SE for a in ARM], 4)
add('J 表：加粗者是该格最强', T_('J'), 64, sum([c.startswith('\\textbf') for c in r[4:8]] == [o == st[k] for o in O4] for r, k in zip(tj, SE)))
tab('J 表：逐格 r', T_('J'), [num(r[8])[0] for r in tj], [100 * (1 - mj[i, c, 'pdws'] / mj[i, c, st[i, c][0]]) for i, c in SE], 1)
tab('断电表', T_('outage'), [float(v) for r in tu for c in r[2:] for v in c.split('/')], [100 * X(i, c, a, l).mean() for i, c in SE for a in ARM for l in (0, 1)], 2)

# ---------------------------------------------------------------- 平均/最大断电率、λ
tl = tabs(T_('lambda'))[0]; hd = re.findall(r'\\multicolumn\{6\}\{@\{\}l\}\{(.*?)\}\\\\', tex(T_('lambda')))
add('λ 表：行名', T_('lambda'), NC, hd); add('λ 表：λ 列', T_('lambda'), 55, sum(float(r[0]) == LA[k % 5] for k, r in enumerate(tl)))
tab('λ 表', T_('lambda'), [v for r in tl for c in r[1:] for v in num(c)], [v for i in CD for l in LA for nm in ('SoC-0.2', 'Greedy', 'Greedy-P', 'Fluid-RS', 'V') for v in RL[i, nm, l]], 1)
m = {(i, nm): RL[i, nm, 0] for i in range(1, 11) for _, nm, _ in O4}; x = {(i, nm): RL[i, nm, 1] for i in range(1, 11) for _, nm, _ in O4}
up = lambda nm: [i for i in range(1, 11) if m[i, nm][0] < 0]; o1 = up('SoC-0.2') == up('Greedy') == list(range(1, 11)); o2 = up('Greedy-P') == [i for i in range(1, 11) if i != 5]; omx = all(v[0] > 0 for v in x.values())
ot = [-m[i, 'Greedy'][0] for i in range(1, 11) if i != 4]; g = [-m[4, nm][0] for nm in ('Greedy', 'SoC-0.2', 'Greedy-P', 'Fluid-RS')]; fb = [i for i in range(1, 11) if i != 4 and not m[i, 'Fluid-RS'][1] > 0]
chk('平均断电（正文）', S7, None, o1 and omx, g)
chk('平均断电（讨论）', DI, None, o1, g[0])
chk('平均断电（结论）', CO, None, o1 and c1 and ck, up('Greedy'))
chk('平均断电（补充）', SH, None, o1 and o2 and fb == [5] and m[5, 'Fluid-RS'][1] < 0 < m[5, 'Fluid-RS'][2], (ot, g, fb))
xs = [v[0] for v in x.values()]; chk('最大断电（补充）', SH, None, omx, (min(xs), max(xs)))
q4 = [RL[4, nm, .25] for nm in ('SoC-0.2', 'Greedy', 'Greedy-P')]; q7 = RL[7, 'Greedy', .25]; ng = [(i, nm) for i in range(1, 11) for _, nm, _ in O4 if RL[i, nm, .25][0] < 0]
chk('λ=0.25（补充）', SH, None, ng == [(4, 'SoC-0.2'), (4, 'Greedy'), (4, 'Greedy-P'), (4, 'Fluid-RS'), (7, 'Greedy')] and all(v[2] < 0 for v in (*q4, q7)) and RL[4, 'Fluid-RS', .25][2] > 0, ng)

# ---------------------------------------------------------------- 对变体
t1, t2 = tabs(T_('variant')); VV = {x['cond']: x for x in H['variant']}; dv = {i: dd(i, 'dws0') for i in CD}
add('对变体：与 H.json 一致', 'H.json variant', 11, sum(wtl(d) == VV[i]['wtl'] and abs(d.mean() - VV[i]['mean']) < 1e-12 and abs(hl(d) - VV[i]['hl']) < 1e-12 and np.allclose(q(d[IX].mean(1)), VV[i]['ci'], atol=1e-10) for i, d in dv.items()))
add('对变体表：行名、胜平负', T_('variant'), 22, sum(r[0] == NC[i] and [int(v) for v in r[1].split('/')] == wtl(dv[i]) for i, r in enumerate(t1)) + sum(r[0] == NC[i] for i, r in enumerate(t2)))
tab('对变体表：均差、HL', T_('variant'), [num(r[k])[0] for r in t1 for k in (2, 3)], [v for i in CD for v in (dv[i].mean(), hl(dv[i]))], 5); tab('对变体表：区间', T_('variant'), [v for r in t1 for v in num(r[4])], [v for i in CD for v in q(dv[i][IX].mean(1))], 4)
tab('对变体表：r', T_('variant'), [v for r in t2 for c in r[1:] if c != '--' for v in num(c)], [v for k in ks for v in RV[k]], 2)
va = {i: RV[i, '全部格'] for i in range(1, 11)}; wv, bv = [i for i in va if va[i][2] < 0], [i for i in va if va[i][1] > 0]; v9 = {i: RV[i, 'ρ=0.9'] for i in range(7)}
chk('对变体（补充）', SH, None, wv == [4, 5] and bv == [1, 2, 3, 8] and v9[6][2] < 0 and v9[0][2] < 0, (wv, bv))
for n, fr in ((S7, None), (DI, None)): chk('对变体（正文、讨论）', n, None, wv == [4, 5], wv)

mt = [cells(l) for l in tex(MT).split('\n') if ' & ' in l][2:]; sup = {'Greedy': '', 'SoC-0.2': '$^{\\mathrm s}$', 'Greedy-P': '$^{\\mathrm p}$'}
add('正文小表：行名、最强者标记、更差格数', MT, 10, sum(r[0] == NC[i] and [re.sub(r'^.*?\]', '', c) for c in r[1:4] if c != '--'] == [sup[BS[i, g_]] for g_, _ in gr(i)] and r[6] == '%d/%d' % (sum(w[0] == i for w in ws), len(CD[i][1])) for i, r in zip(range(1, 11), mt)), ok=len(mt) == 10 and all(r[0] == NC[i] and [re.sub(r'^.*?\]', '', c) for c in r[1:4] if c != '--'] == [sup[BS[i, g_]] for g_, _ in gr(i)] and r[6] == '%d/%d' % (sum(w[0] == i for w in ws), len(CD[i][1])) for i, r in zip(range(1, 11), mt)))
tab('正文小表：对最强者的 r', MT, [v for r in mt for c in r[1:4] if c != '--' for v in num(c.split('$^')[0])], [v for i in range(1, 11) for g_, _ in gr(i) for v in RD[i, g_, BS[i, g_]]], 1)
tab('正文小表：平均断电的 r', MT, [num(r[4])[0] for r in mt], [m[i, 'Greedy'][0] for i in range(1, 11)], 1); tab('正文小表：对变体', MT, [v for r in mt for v in num(r[5])], [v for i in range(1, 11) for v in va[i]], 1)

# ---------------------------------------------------------------- 增益失配的能量上界；冻结前已知的 8–46%
DG = {(r['label'], r['K'], r['rho_net'], r['seed']): r['diag']['pdws'] for r in FL['H_cond']}
ge = {K: [k for k in DG if k[0] == 'gerr3' and k[1] == K] for K in (20, 40)}; fa = {K: sorted({f(DG[k]['emax_gain'][0], 1) for k in ge[K]}) for K in ge}
rt = {K: [DG[k]['emax_over_L'] / DG[('A',) + k[1:]]['emax_over_L'] for k in ge[K]] for K in ge}; th = [DG[('A',) + k[1:]]['thmax_min_frac'] - DG[k]['thmax_min_frac'] for k in ge[40]]; th9 = [DG[('A',) + k[1:]]['thmax_min_frac'] - DG[k]['thmax_min_frac'] for k in ge[20]]
okb = fa == {20: ['11.6'], 40: ['13.0']} and len(ge[20]) == len(ge[40]) == 160 and max(abs(np.subtract(rt[20], 1))) < 1e-12 and {f(v, 2) for v in rt[40]} == {'1.38'} and max(map(abs, th9)) < 1e-12
chk('11.6/13.0 倍乘在整流前；上界 N=9 不变、N=16 为 1.38 倍', SH, None, okb, (fa, max(rt[20]), min(rt[40]), max(rt[40]), min(th), max(th)), 'raw diag')
B7 = os.path.join(ROOT, 'results', 'main'); RR = [r for r in load(os.path.join(B7, 'R27.jsonl')) if r['label'] == 'gerr3']
M1 = {(r['N'], r['rho_net'], r['seed']): r['diag']['pdws']['emax_over_L'] for r in load(os.path.join(B7, 'M1_fast.jsonl')) if r['label'] == 'A'}
e27 = {N: {round(r['diag']['pdws']['emax_over_L'] / M1[r['N'], r['rho_net'], r['seed']], 2) for r in RR if r['N'] == N} for N in (9, 16)}
chk('主评测同样', SR, None, e27 == {9: {1.0}, 16: {1.38}}, e27, 'results/main/R27 diag')
old = [r for n in os.listdir(B7) if n.endswith('.jsonl') for r in load(os.path.join(B7, n)) if r['label'] in ('pos0.2', 'ph20', 'fail10', 'gerr3', 'rice-4.3', 'thr_obs', 'A') and (r.get('cfg') or {}).get('rect') == 'xiaoA' and 'greedy' in (r.get('J') or {}) and 'pdws' in r['J']]
ou = collections.defaultdict(lambda: [0, 0]); seen = set()
for r in old:
    k = (r['label'], r['N'], r['K'], r['rho_net'], r['seed'])
    if k in seen: continue
    seen.add(k)
    for i in range(1, 11):
        if r['label'] == CD[i][0] and (r['N'], r['K'], r['rho_net']) in CD[i][1]: ou[i][0] += r['J']['pdws']; ou[i][1] += r['J']['greedy']
o_ = {i: 100 * (1 - a / b) for i, (a, b) in sorted(ou.items())}
chk('冻结前已知：对未调参 Greedy 低 8–46%', SH, None, len(o_) == 10 and (f(min(o_.values()), 0), f(max(o_.values()), 0)) == ('8', '46'), o_, 'results/main')

chk('对各格平均而言（正文）', S7, None, c1, '有', '全文搜索')
R.dump(os.path.join(HERE, 'a13_out.json'))
print('补充 H 核对 %d 项；%d 项不符' % (len(R.items), sum(not i['ok'] for i in R.items)))
