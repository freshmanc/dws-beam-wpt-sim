"""补充 F 写进论文的数字的独立核对：只读 results/addendum_F/out/*.jsonl、results/probe_spillover/*.jsonl 原始输出和冻结文件，
不读 F.json / F.md，不调用 figs/、supp/figs/ 下脚本。J 从逐节点断电率重算；合并 120 项用的另外 96 个 p 值由 a10 从原始数据重算后取用。
正文句子：只列重算值和判断条件。补充材料的表：逐格解析 .tex 与重算值比较。"""
import sys, os, re, json, io, contextlib, hashlib, runpy
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import Rec, f, ROOT
PAPER = os.path.dirname(HERE); FO = os.path.join(ROOT, 'results', 'addendum_F', 'out')
R = Rec(); _t = {}
def tex(n):
    if n not in _t: _t[n] = open(os.path.join(PAPER, n), encoding='utf-8').read()
    return _t[n]
def chk(what, loc, _, cond=None, val='', src='F_formal U'):
    """公开版:只记录由原始输出重算的值和判断条件;与论文正文文字的比对已去掉(正文不在本仓库)。cond 为 None 表示只列重算值,不判。"""
    R.add('F', what, loc, '', val, src, ok=True if cond is None else bool(cond), note='(只列重算值)' if cond is None else '')
load = lambda p: [json.loads(l) for l in open(p)]
J = lambda u: .5 * sum(u) / len(u) + .5 * max(u)
CE = [(N, p) for N in (9, 16) for p in (.9, 1.0, 1.1, 1.2)]; HI = [1, 2, 3, 5, 6, 7]
O3 = (('soc02', 'SoC-0.2'), ('greedy', 'Greedy'), ('gpred', 'Greedy-P'))
AB, IN, S6, S7, DI, CO = 'sec_abstract.tex', 'sec1_intro.tex', 'sec6_setup.tex', 'sec7_results.tex', 'sec8_discussion.tex', 'sec9_conclusion.tex'
SF, SU = 'supp/sec_addendum_F.tex', 'supp/sec_addendum.tex'
num = lambda x: [float(v) for v in re.findall(r'[+-]?\d+\.?\d*(?:e[+-]?\d+)?', x.replace('$-$', '-'))]
def rows(name):
    """表的数据行：每行切成单元格。"""
    b = tex('supp/figs/' + name); b = b[b.index('\\toprule'):b.index('\\bottomrule')]
    return [[c.strip() for c in l.replace('\\midrule', '').split('\\\\')[0].split('&')] for l in b.split('\n') if '&' in l]
def tab(what, name, got, want, nd, src):
    """got：表中解析出的数；want：重算值；按表的小数位比较。"""
    bad = [(g, w) for g, w in zip(got, want) if abs(g - w) > .5 * 10 ** -nd + 1e-9]
    R.add('F', what, name, '%d 格' % len(got), '%d 格，不符 %s' % (len(want), bad[:4]), src, ok=len(got) == len(want) > 0 and not bad)

# ---------------------------------------------------------------- 完整性、冻结
FL = {n: load(os.path.join(FO, n + '.jsonl')) for n in ('F_tune_soc', 'F_tune_greedy', 'F_tune_gpred', 'F_confirm', 'F_formal')}
runs = {n: sum(len(r['U']) for r in v) for n, v in FL.items()}
bad = sum(bool(r['err']) or any(x != 'ok' for x in r['consist'].values()) or any(x != 'ok' for x in r['econsist'].values()) for v in FL.values() for r in v)
sl = runs['F_tune_soc'] + runs['F_tune_greedy'] + runs['F_tune_gpred']
chk('运行次数', SF, None, (sl, runs['F_confirm'], runs['F_formal'], bad) == (11640, 1600, 5760, 0), (runs, bad), '全部 jsonl')
jm = max(abs(J(r['U'][a]) - r['J'][a]) for v in FL.values() for r in v for a in r['U'])
R.add('F', 'J 与逐节点断电率重算一致', '全部 jsonl', '<1e-12', '%.1e' % jm, 'raw U', ok=jm < 1e-12)
sd = {n: sorted({r['seed'] for r in v}) for n, v in FL.items()}
chk('种子段', SF, None, all(sd[n] == list(range(91000, 91010)) for n in FL if 'tune' in n) and sd['F_confirm'] == list(range(91010, 91020)) and sd['F_formal'] == list(range(83000, 83080)), {n: (v[0], v[-1]) for n, v in sd.items()}, 'raw seed')
chk('正式种子（正文）', S7, None, len(sd['F_formal']) == 80, 80, 'raw seed')
sha = lambda n: hashlib.sha256(open(os.path.join(ROOT, 'preregistration', n), 'rb').read()).hexdigest()
h1, h2 = sha('PREREG_ADDENDUM_F_v1.md'), sha('PREREG_ADDENDUM_F_v1_附录.md')
R.add('F', '两份冻结文件的 SHA-256', SF, '文件、论文、每行记录三者相同', (h1[:12], h2[:12]), '冻结文件', ok=all(r['prereg_sha256'] == h1 for v in FL.values() for r in v) and all(r['appendix_sha256'] == h2 for r in FL['F_formal']))
R.add('F', '仿真代码版本', SF, 'a2a4f352f7ba', {r['code_sha'] for v in FL.values() for r in v}, 'raw code_sha', ok={r['code_sha'] for v in FL.values() for r in v} == {'a2a4f352f7ba'})
R.add('F', '正式段整流', SF, 'measured', {r['cfg']['rect'] for r in FL['F_formal']}, 'raw cfg', ok={r['cfg']['rect'] for r in FL['F_formal']} == {'xiaoA'})

# ---------------------------------------------------------------- 选参
def S(n):
    v = FL[n]; kw = {a[0]: a[2] for a in v[0]['arms']}
    return kw, {i: sum(np.mean([J(r['U'][i]) for r in v if (r['N'], r['rho_net']) == CE[c]]) for c in HI) for i in kw}
(Ks, Ss), (Kg, Sg), (Kq, Sq) = S('F_tune_soc'), S('F_tune_greedy'), S('F_tune_gpred')
def pick(s): m = min(s.values()); t = sorted(i for i in s if s[i] <= 1.001 * m); return t[0], t
ps, pg, pq = pick(Ss), pick(Sg), pick(Sq)
ch = lambda s, i, d: f(100 * (s[i] / s[d] - 1), 1)
chk('网格大小', S7, None, (len(Ks), len(Kg), len(Kq)) == (58, 70, 66), (len(Ks), len(Kg), len(Kq)), 'F_tune arms')
chk('两轮网格大小（补充）', SF, None, (len(Ks), len(Kg), len(Kq)) == (58, 70, 66), '第一轮 58/64/60 见 a10', 'F_tune arms')
chk('SoC-0.2 选中', SF, None, Ks[ps[0]] == {'band': .5, 'q': 1, 'norm': 'abs'} and len(ps[1]) == 4 and Ks['S19'] == {'band': .2, 'q': 0, 'norm': 'abs'}, ps, 'F_tune_soc')
chk('Greedy 选中', SF, None, (Kg[pg[0]]['form'], Kg[pg[0]]['h0'], Kg[pg[0]]['p'], Kg[pg[0]]['norm']) == ('pow', 100, 1, 'abs'), pg, 'F_tune_greedy')
chk('Greedy-P 选中', SF, None, Kq[pq[0]] == {'H': 30, 'a': .25, 'u': 'U5', 'R': 'D', 'norm': 'abs'}, pq, 'F_tune_gpred')
ends = Kq[pq[0]]['H'] == min(v['H'] for v in Kq.values()) and Kq[pq[0]]['a'] == min(v['a'] for v in Kq.values())
inn = .0 < Ks[ps[0]]['band'] < 1 and 0 < Ks[ps[0]]['q'] < 4 and 1 < Kg[pg[0]]['h0'] < 1000 and .5 < Kg[pg[0]]['p'] < 8
chk('端点说明', SF, None, ends and inn, (ends, inn), 'F_tune arms')
chk('端点说明（正文）', S7, None, ends, ends, 'F_tune arms')
def grid(name, k, s, d, skip):
    return sorted(num(c)[0] for r in rows(name) for c in r[skip:] if re.fullmatch(r'(\\textbf\{)?(\$-\$|\+)?\d+\.\d\}?(\$\^\\ast\$)?', c)), sorted(100 * (v / s[d] - 1) for v in s.values())
g = [c for r in rows('tab_s_tuneF_greedy.tex') for c in r]
gm = [m for c in g for m in re.findall(r'(?:\$-\$|\+)?\d+\.\d(?=\}*(?:\$\^\\ast\$)?\}*$)', c) if 'p{=}' not in c]
tab('Greedy 网格表（数值集合）', 'tab_s_tuneF_greedy', sorted(num(x)[0] for x in gm), sorted(100 * (v / Sg['G02'] - 1) for v in Sg.values()), 1, 'F_tune_greedy')
tab('SoC-0.2 网格表（数值集合）', 'tab_s_tuneF_soc', *grid('tab_s_tuneF_soc.tex', Ks, Ss, 'S19', 1), 1, 'F_tune_soc')
tab('Greedy-P 网格表（数值集合）', 'tab_s_tuneF_gpred', *grid('tab_s_tuneF_gpred.tex', Kq, Sq, 'Q27', 3), 1, 'F_tune_gpred')
# 位置抽核：按参数取格
rs = {r[0]: r[1:] for r in rows('tab_s_tuneF_soc.tex')}
pos = all(abs(num(rs['%g' % v['band']][(0, 1, 2, 4).index(v['q']) + 4 * (v['norm'] == 'load')])[0] - 100 * (Ss[i] / Ss['S19'] - 1)) < .0501 for i, v in Ks.items())
rq, cur = {}, [None, None]
for r in rows('tab_s_tuneF_gpred.tex')[2:]:
    cur = [r[0] or cur[0], r[1] or cur[1]]; rq[cur[0], cur[1], float(r[2])] = r[3:]
pos2 = all(abs(num(rq[{'abs': 'J', 'load': 's'}[v['norm']], '%d~s' % v['H'], float(v['a'])][int(v['u'][1]) - 1 + 5 * (v['R'] == 'B')])[0] - 100 * (Sq[i] / Sq['Q27'] - 1)) < .0501 for i, v in Kq.items())
rg = {}
for r in rows('tab_s_tuneF_greedy.tex')[2:]:
    m = re.search(r'(h_0|tau_h)\{=\}(\d+)', r[1]); rg[(m.group(1), float(m.group(2))) if m else 'lin' if 'SoC' in r[0] else 'hd'] = r[2:]
def gcell(v):
    if v['form'] == 'exp': return re.sub(r'\\multicolumn\{5\}\{c\}', '', rg['tau_h', v['tau_u']][v['norm'] == 'load'])
    return (rg['h_0', v['h0']] if v['form'] == 'pow' else rg['lin'])[(.5, 1, 2, 4, 8).index(v['p']) + 5 * (v['norm'] == 'load')]
pos3 = all(abs(num(gcell(v))[0] - 100 * (Sg[i] / Sg['G02'] - 1)) < .0501 for i, v in Kg.items())
R.add('F', '三张网格表逐格（按参数定位）', '194 格', 'True', pos and pos2 and pos3, 'F_tune_*')

# ---------------------------------------------------------------- 确认
C = FL['F_confirm']; Z = lambda a, lab: sum(np.mean([J(r['U'][a]) for r in C if (r['N'], r['rho_net']) == CE[c] and r['label'] == lab]) for c in HI)
arms = ['soc02_def', 'soc02_ns', 'soc02_sel', 'greedy_def', 'greedy_ns', 'greedy_sel', 'gpred_defD', 'gpred_defB', 'gpred_ns', 'gpred_sel']
W = {a: (Z(a, 'lin'), Z(a, 'A')) for a in arms}
got = [v for r in rows('tab_s_tuneF_confirm.tex')[1:] for c in r[2:] for v in num(c)]
tab('确认表', 'tab_s_tuneF_confirm', got, [x for a in arms for x in (*W[a], sum(W[a]))], 4, 'F_confirm')
chk('三个都采用新选版', SF, None, all(min((a for a in arms if a.startswith(m + '_')), key=lambda a: sum(W[a])) == m + '_sel' for m, _ in O3), {a: round(sum(v), 4) for a, v in W.items()}, 'F_confirm')

# ---------------------------------------------------------------- 正式段：24 项检验
F = FL['F_formal']; M = {a: np.full((80, 8), np.nan) for a in F[0]['U']}
for r in F:
    for a, u in r['U'].items(): M[a][r['seed'] - 83000, CE.index((r['N'], r['rho_net']))] = J(u)
assert not any(np.isnan(m).any() for m in M.values())
kw = {a[0]: a[2] for a in F[0]['arms']}
R.add('F', '正式段用的就是选中配置', 'F_formal arms', '同', '同' if (kw['soc02_adopt'], kw['greedy_adopt'], kw['gpred_adopt']) == (Ks[ps[0]], Kg[pg[0]], Kq[pq[0]]) and all(r['arms'] == F[0]['arms'] for r in F) else '不同', 'raw arms')
def pv(d):
    d = np.where(np.abs(d) < 1e-12, 0, d); return float(wilcoxon(d, zero_method='wilcox', method='auto').pvalue) if d.any() else 1.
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
for o, nm in O3:
    for c in range(8):
        d = M[o + '_adopt'][:, c] - M['pdws'][:, c]
        T.append(dict(o=nm, c=c, d=d.mean(), hl=hl(d), ci=q(d[IX].mean(1)), p=pv(d), w=[int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())]))
with contextlib.redirect_stdout(io.StringIO()):
    A = runpy.run_path(os.path.join(HERE, 'a10_addendum.py'))
p96 = [('cost', x[0], x[1], x[4]) for x in A['FA']] + [('equal', x[0] + ' %g' % x[1], x[2], x[6]) for x in A['FB']] + [('tuned', x[0], x[1], x[4]) for x in A['TT']]
h24, h96, h120 = holm([t['p'] for t in T]), holm([x[3] for x in p96]), holm([x[3] for x in p96] + [t['p'] for t in T])
for t, a, b in zip(T, h24, h120[96:]): t.update(ph=a, pj=b, t=tier(a, t['d'], t['hl']), tj=tier(b, t['d'], t['hl']))
by = {(t['o'], t['c']): t for t in T}
SYM = {'win': '$\\bullet$\\,win', 'mwin': '$\\circ$\\,m.\\ win', 'nd': '--\\,n.d.d.', 'mloss': '$\\triangle$\\,m.\\ loss', 'loss': '$\\blacktriangle$\\,loss'}
tr = rows('tab_s_tunedF_tests.tex')[1:]
tab('24 项表：均差、HL', 'tab_s_tunedF_tests', [v for r in tr for v in (num(r[3])[0], num(r[4])[0])], [v for t in T for v in (t['d'], t['hl'])], 5, 'F_formal U')
tab('24 项表：区间', 'tab_s_tunedF_tests', [v for r in tr for v in num(r[5])], [v for t in T for v in t['ci']], 4, 'F_formal U')
R.add('F', '24 项表：胜/平/负、判读', 'tab_s_tunedF_tests', '24 行', sum([int(x) for x in r[2].split('/')] == t['w'] and r[9] == SYM[t['t']] and r[1] == '%d/%.1f' % CE[t['c']] for r, t in zip(tr, T)), 'F_formal U', ok=all([int(x) for x in r[2].split('/')] == t['w'] and r[9] == SYM[t['t']] for r, t in zip(tr, T)) and len(tr) == 24)
R.add('F', '24 项表：三列 p', 'tab_s_tunedF_tests', '72 格相对误差<6%', '%.3f' % max(abs(num(r[i])[0] / t[k] - 1) for r, t in zip(tr, T) for i, k in ((6, 'p'), (7, 'ph'), (8, 'pj'))), 'F_formal U + 96 项', ok=all(abs(num(r[i])[0] / t[k] - 1) < .06 for r, t in zip(tr, T) for i, k in ((6, 'p'), (7, 'ph'), (8, 'pj'))))
cnt = lambda cs: {k: sum(t['t'] == k for t in T if t['c'] in cs) for k in ('win', 'mwin', 'nd', 'mloss', 'loss')}
who = lambda k, cs: [(t['o'], *CE[t['c']]) for t in T if t['t'] == k and t['c'] in cs]
P = {r: [i for i in range(8) if CE[i][1] == r] for r in (.9, 1.0, 1.1, 1.2)}
R.add('F', '每个 ρ 的计数', '§7 判定', "[(6,0,0,0),(3,2,1,0),(1,2,2,1),(0,2,2,2)]".replace(',', ', ').replace('), (', '), ('), [tuple(cnt(P[r])[k] for k in ('win', 'mwin', 'nd', 'mloss')) for r in (1.2, 1.1, 1.0, .9)], 'F_formal U')
only12 = [r for r in P if all(t['t'] in ('win', 'mwin') for t in T if t['c'] in P[r])] == [1.2]
for n, fr in ((AB, None), (IN, None), (S7, None), (CO, None), (SF, None)):
    chk('只有 ρ=1.2 成立', n, None, only12, only12)
z = by['Greedy', 1]
for n, fr in ((AB, None), (IN, None), (CO, None)):
    chk('点名 Greedy N9 ρ1.0', n, None, z['t'] == 'mloss' and by['Greedy', 0]['t'] == 'mloss' and who('nd', HI) == [('SoC-0.2', 9, 1.0), ('Greedy', 9, 1.1), ('Greedy-P', 9, 1.0)] and [w for w in who('mloss', HI)] == [('Greedy', 9, 1.0)] and not who('loss', range(8)), z['t'])
c9 = tuple(cnt(P[.9])[k] for k in ('win', 'mwin', 'nd', 'mloss')) == (0, 2, 2, 2)
for n, fr in ((AB, None), (S7, None), (SF, None)):
    chk('ρ=0.9 单独一句', n, None, c9, cnt(P[.9]))
hi = 100 * (M['pdws'][:, 1].sum() / M['greedy_adopt'][:, 1].sum() - 1)
chk('ρ=1.1（正文）', S7, None, who('nd', P[1.1]) == [('Greedy', 9, 1.1)], who('nd', P[1.1]))
chk('ρ=1.0（正文）', S7, None, who('nd', P[1.0]) == [('SoC-0.2', 9, 1.0), ('Greedy-P', 9, 1.0)] and all(w[1] == 16 for w in who('win', P[1.0]) + who('mwin', P[1.0])), (z['d'], hi))
chk('ρ=0.9（正文）', S7, None, who('mloss', P[.9]) == [('Greedy', 9, .9), ('Greedy-P', 9, .9)] and who('nd', P[.9]) == [('SoC-0.2', 9, .9), ('Greedy', 16, .9)], who('mloss', P[.9]))
chk('讨论 (2) 的点名', DI, None, all(t['t'] not in ('win', 'mwin') for t in T if t['c'] in (0, 1)) and who('mloss', (0, 1)) == [('Greedy', 9, .9), ('Greedy', 9, 1.0), ('Greedy-P', 9, .9)], who('mloss', (0, 1)))
chk('讨论：逐格写谁的平均 J 更低', DI, None, [by['Greedy', c]['d'] < 0 for c in range(8)] == [1, 1, 0, 0, 0, 0, 0, 0] and [(M['dws0'] - M['greedy_adopt']).mean(0)[c] > 0 for c in (0, 1)] == [1, 1] and [w for w in who('nd', range(8)) if w[0] == 'Greedy'] == [('Greedy', 9, 1.1), ('Greedy', 16, .9)], (by['Greedy', 0]['d'], by['Greedy', 1]['d']))
chk('补充逐格 1.1', SF, None, who('win', P[1.1]) == [(o, 16, 1.1) for _, o in O3] and who('mwin', P[1.1]) == [('SoC-0.2', 9, 1.1), ('Greedy-P', 9, 1.1)], cnt(P[1.1]))
chk('补充逐格 1.0', SF, None, who('win', P[1.0]) == [('SoC-0.2', 16, 1.0)] and who('mwin', P[1.0]) == [('Greedy', 16, 1.0), ('Greedy-P', 16, 1.0)], cnt(P[1.0]))
chk('补充逐格 0.9', SF, None, who('mwin', P[.9]) == [('SoC-0.2', 16, .9), ('Greedy-P', 16, .9)], cnt(P[.9]))
fam = lambda k: holm([x[3] for x in p96 if x[0] == k])
hf = np.concatenate([fam(k) for k in ('cost', 'equal', 'tuned')])
lost = [p96[i][:3] for i in range(96) if hf[i] <= .05 < h120[i]]; lost96 = [p96[i][:3] for i in range(96) if hf[i] <= .05 < h96[i]]
chk('合并 120 项：24 项不变、两项只在族内显著', SF, None, lost == lost96 and all(t['t'] == t['tj'] for t in T) and sorted(map(str, lost)) == sorted(map(str, [('equal', 'dws0_e 0.1', (16, .9)), ('tuned', 'greedy', (9, .9))])), lost, '120 项 Holm')
only2 = len(lost)
R.add('F', '族内显著而 120 项下不显著的个数', '120 项 Holm', 2, only2, '96 个 p 由 a10 从原始数据重算')
for n, fr in ((S7, None), (SU, None), (SU, None), (SF, None), (S6, None)): chk('跨族说明', n, None, only2 == 2, only2, '120 项 Holm')

# ---------------------------------------------------------------- 相对降幅
def red(a, b, ix): x, y = M[a][:, ix].sum(1), M[b][:, ix].sum(1); return 100 * (1 - x.sum() / y.sum()), 100 * q(1 - x[IX].sum(1) / y[IX].sum(1))
GR = (HI, [2, 3, 6, 7], [1, 5], [0, 4])
rr = {(nm, k): red('pdws', o + '_adopt', ix) for o, nm in O3 for k, ix in enumerate(GR)}
s6 = {nm: rr[nm, 0][0] for _, nm in O3}
R.add('F', '六格里最强的是 Greedy', '', 'Greedy', min(s6, key=s6.get), 'F_formal U')
r0, c0 = rr['Greedy', 0]; m1 = (f(r0, 1), f(c0[0], 1), f(c0[1], 1))
g3 = [tuple(f(x, 1) for x in (rr['Greedy', k][0], *rr['Greedy', k][1])) for k in (0, 2, 3)]
chk('主要数字与 ρ=0.9（正文第 7 节，第二份补充；ρ=1.0 见下面补充表的核对）', S7, None, g3[2][0] == '-0.1', g3)
f1 = lambda k: (f(rr['Greedy', k][0], 1), f(rr['Greedy', k][1][0], 1), f(rr['Greedy', k][1][1], 1))
_r4 = rows('tab_s_tunedF_reduction.tex')[1:]
for k, w in ((1, 'ρ≥1.1'), (2, 'ρ=1.0'), (3, 'ρ=0.9')):
    R.add('F', '对 Greedy 分组降幅 ' + w + '（补充表；正文已改用补充 G）', _r4[k][0], [f(x, 2) for x in num(_r4[k][2])], [f(x, 2) for x in (rr['Greedy', k][0], *rr['Greedy', k][1])], 'F_formal U')
chk('主要数字（补充）', SF, None, None, (r0, *c0))
rt = rows('tab_s_tunedF_reduction.tex')[1:]
wt = [red('pdws', o + '_adopt', ix) for ix in list(GR) + [[c] for c in range(8)] for o, _ in O3]
tab('降幅表', 'tab_s_tunedF_reduction', [v for r in rt for c in r[1:] for v in num(c)], [v for a, b in wt for v in (a, *b)], 2, 'F_formal U')
E2 = load(os.path.join(ROOT, 'results', 'addendum_E', 'E2_formal.jsonl')); ME = {}
for r in E2:
    for a, u in r['U'].items(): ME[a, CE.index((r['N'], r['rho_net'])), r['seed']] = J(u)
se = sorted({r['seed'] for r in E2}); rE = lambda b, ix: 100 * (1 - sum(ME['pdws', c, s] for c in ix for s in se) / sum(ME[b, c, s] for c in ix for s in se))
w3 = [v for ix in [HI, [0, 4]] + [[c] for c in range(8)] for o, _ in O3 for v in (rE(o, ix), rE(o + '_adopt', ix), red('pdws', o + '_adopt', ix)[0])]
tab('三套并列表', 'tab_s_tunedF_three', [v for r in rows('tab_s_tunedF_three.tex')[2:] for c in r[1:] for v in num(c)], w3, 1, 'E2_formal U + F_formal U')

b3 = {nm: tuple(f(x, 1) for x in (rE(o, HI), rE(o + '_adopt', HI), red('pdws', o + '_adopt', HI)[0])) for o, nm in O3}
chk('三套并列（正文只写 Greedy，写明批次；三个方法见上面补充表的核对）', S7, None, set(se) == set(range(82040, 82080)), b3, 'E2_formal、F_formal U')

# ---------------------------------------------------------------- 只描述
DP = [('dws0', o + '_adopt') for o, _ in O3] + [('pdws_ns', o + '_ns') for o, _ in O3] + [(o + '_adopt', o + '_ns') for o, _ in O3] + [('pdws', 'dws0')]
dr = [r for r in rows('tab_s_tunedF_desc_d.tex') if len(r) == 9][1:]
tab('描述表：均差', 'tab_s_tunedF_desc_d', [num(c)[0] for r in dr for c in r[1:]], [v for a, b in DP for v in (M[b] - M[a]).mean(0)], 5, 'F_formal U')
gr = [[red(a, b, ix) for ix in GR] for a, b in DP]
tab('描述表：降幅', 'tab_s_tunedF_desc_r', [v for r in rows('tab_s_tunedF_desc_r.tex')[1:] for c in r[1:] for v in num(c)], [v for x in gr for a, b in x for v in (a, *b)], 2, 'F_formal U')
u = [f(x[0][0], 1) for x in gr]
chk('描述 (i)', SF, None, (M['dws0'] - M['greedy_adopt']).mean(0)[:2].min() > 0, u[:3])
chk('描述 (ii)', SF, None, None, u[3:6])
chk('描述 (iii)', SF, None, None, u[6:9])
md = 100 * abs((M['pdws'] - M['dws0']).mean(0)).max()
chk('描述 (iv)', SF, None, None, (u[9], gr[9][3][0], md))
m2 = 100 * max(abs(np.mean([ME['pdws', c, s] - ME['dws0', c, s] for s in se])) for c in range(8))
main = json.load(open(os.path.join(HERE, 'a1_out.json'))); mm = [i for i in main if i['what'].startswith('对变体 |d| 最大')]
for n, fr in ((AB, None), (S7, None), (CO, None)):
    chk('变体差距 0.5 点以内', n, None, max(md, m2) < .5 and mm and mm[0]['ok'], (md, m2, mm[0]['value'] if mm else None), 'F_formal、E2_formal、M1')

Um = {(a, k): np.full((80, 8), np.nan) for a in M for k in 'mx'}
for r in F:
    for a, u in r['U'].items():
        i, c = r['seed'] - 83000, CE.index((r['N'], r['rho_net'])); Um[a, 'm'][i, c], Um[a, 'x'][i, c] = sum(u) / len(u), max(u)
def tabs2(name):
    out = []
    for b in tex('supp/figs/' + name).split('\\toprule')[1:]:
        out.append([[c.strip() for c in l.replace('\\midrule', '').split('\\\\')[0].split('&')] for l in b[:b.index('\\bottomrule')].split('\n') if ' & ' in l][1:])
    return out
A5 = ['pdws', 'dws0', 'soc02_adopt', 'greedy_adopt', 'gpred_adopt']; tl = tabs2('tab_s_tunedF_lambda.tex')
tab('平均/最大断电率表', 'tab_s_tunedF_lambda', [float(c) for r in tl[0] for c in r[1:]], [100 * Um[a, k][:, c].mean() for k in 'mx' for a in A5 for c in range(8)], 2, 'F_formal U')
def rl(b, l, ix, a='pdws'):
    x, y = [((1 - l) * Um[z, 'm'] + l * Um[z, 'x'])[:, ix].sum(1) for z in (a, b)]
    return 100 * (1 - x.sum() / y.sum()), *(100 * q(1 - x[IX].sum(1) / y[IX].sum(1)))
LA = (0, .25, .5, .75, 1); OB = ['soc02_adopt', 'greedy_adopt', 'gpred_adopt', 'dws0']
tab('降幅随 λ 表', 'tab_s_tunedF_lambda', [v for r in tl[1] for c in r[1:] for v in num(c)], [v for ix in (HI, [3, 7]) for b in OB for l in LA for v in rl(b, l, ix)], 1, 'F_formal U')
R.add('F', 'λ=0.5 时与主要数字相同', 'tab_s_tunedF_lambda', '%.6f' % r0, '%.6f' % rl('greedy_adopt', .5, HI)[0], 'F_formal U')
lg = [f(rl('greedy_adopt', l, HI)[0], 1) for l in LA]
gl = [r for r in tl[1] if r[0].startswith('Greedy') and 'Greedy-P' not in r[0]]
R.add('F', '降幅随 λ（对 Greedy，补充表；正文已改用补充 G，见 a12）', 'tab_s_tunedF_lambda', [f(num(c)[0], 1) for c in gl[0][1:]], lg, 'F_formal U')
chk('λ=0.25', SF, None, all(rl(b, 0, HI)[0] < 0 for b in OB[:3]), [round(rl(b, 0, HI)[0], 2) for b in OB[:3]])
hm = {b: [CE[c] for c in range(8) if Um['pdws', 'm'][:, c].mean() <= Um[b, 'm'][:, c].mean()] for b in OB[:3]}
hx = {b: [CE[c] for c in range(8) if Um['pdws', 'x'][:, c].mean() >= Um[b, 'x'][:, c].mean()] for b in OB[:3]}
for n, fr in ((AB, None), (IN, None), (DI, None), (CO, None)):
    chk('平均断电更高、最大断电更低', n, None, hm['greedy_adopt'] == [] and hx['greedy_adopt'] == [], (hm['greedy_adopt'], hx['greedy_adopt']))
chk('对另两个方法的方向', SF, None, hx['gpred_adopt'] == [] and max((Um[b, 'x'] - Um['pdws', 'x'])[:, 0].mean() for b in OB[:3]) < .002 and hm == {'soc02_adopt': [], 'greedy_adopt': [], 'gpred_adopt': [(9, 1.2)]} and hx['soc02_adopt'] == hx['greedy_adopt'] == [], (hm, hx))
mt = [[c.strip() for c in l.replace('\\midrule', '').split('\\\\')[0].split('&')] for l in tex('figs/tab_spill.tex').split('\n') if ' & ' in l][1:]
assert [r[0] for r in mt[3:]] == ['$\\bar d$, Fluid-RS, retuned', '$r$ vs strongest of the four (\\%)']  # 这两行来自补充 G，由 a12 核
tab('正文小表：均差', 'figs/tab_spill', [num(c)[0] for r in mt[:3] for c in r[1:]], [t['d'] for t in T], 4, 'F_formal U')
MK = {'win': '$\\bullet$', 'mwin': '$\\circ$', 'nd': '--', 'mloss': '$\\triangle$'}
R.add('F', '正文小表：判档与行名', 'figs/tab_spill', '24 格', sum(c.split('\\,')[1] == MK[by[nm, k]['t']] for (_, nm), r in zip(O3, mt) for k, c in enumerate(r[1:])), 'F_formal U', ok=all(c.split('\\,')[1] == MK[by[nm, k]['t']] and r[0].endswith(', ' + nm) for (_, nm), r in zip(O3, mt) for k, c in enumerate(r[1:])) and len(mt) == 5)
gs = all(min(O3, key=lambda o: M[o[0] + '_adopt'][:, c].mean())[0] == 'greedy' for c in range(8))
tr0 = rows('tab_s_tunedF_reduction.tex')[1:]
gc = [r for r in tr0 if re.match(r'\d+/', r[0])]
tab('逐格对最强者的 r（补充表；正文小表该行已改用补充 G）', 'tab_s_tunedF_reduction', [num(r[2])[0] for r in gc], [red('pdws', 'greedy_adopt', [c])[0] for c in range(8)], 2, 'F_formal U')
R.add('F', '每格最强都是 Greedy', 'F_formal', True, gs, 'F_formal U')
gJ = M['greedy_adopt'].mean(0); sh = [100 * gJ[ix].sum() / gJ[HI].sum() for ix in ([2, 3, 6, 7], [3, 7])]
chk('大 J 格的占比（补充）', SF, None, None, sh)
v1, v2 = red('dws0', 'greedy_adopt', HI)[0], red('pdws', 'dws0', HI)[0]
chk('变体对 Greedy、P-DWS 对变体（2027-01-01 起只在补充）', SF, None, None, (v1, v2))
dn = (M['greedy_ns'] - M['pdws_ns']).mean(0)
chk('都不算溢出时 Greedy 更低的格', S7, None, [CE[c] for c in range(8) if dn[c] < 0] == [(9, .9), (9, 1.0), (16, .9)], dn.round(5))

# ---------------------------------------------------------------- 开发种子小测试
B = load(os.path.join(ROOT, 'results', 'probe_spillover', 'PROBE_spill.jsonl')); V = {a: np.full((20, 8), np.nan) for a in B[0]['U']}
for r in B:
    for a, x in r['U'].items(): V[a][r['seed'] - 91000, CE.index((r['N'], r['rho_net']))] = J(x)
pr = rows('tab_s_tunedF_pilot.tex')[1:]; oa = ['pdws', 'pdws_ns', 'dws0', 'greedy', 'greedy_S', 'greedy_T', 'greedy_TS']; D = V['greedy_TS'] - V['pdws']
tab('小测试表', 'tab_s_tunedF_pilot', [num(c)[0] for r in pr[:8] for c in r[1:]], [v for a in oa for v in V[a].mean(0)] + list(D.mean(0)), 4, 'PROBE_spill U')
R.add('F', '小测试表：赢的种子数', 'tab_s_tunedF_pilot', [int(c.split('/')[0]) for c in pr[8][1:]], [int(x) for x in (D > 1e-12).sum(0)], 'PROBE_spill U')
rp = lambda b: f(100 * (1 - V['pdws'][:, HI].sum() / V[b][:, HI].sum()), 1)
chk('小测试降幅', SF, None, None, (rp('greedy_TS'), rp('greedy_T')), 'PROBE_spill U')
chk('小测试里 Greedy 更低的格', SF, None, [CE[i] for i in range(8) if D.mean(0)[i] < 0] == [(9, .9), (9, 1.0), (16, .9)], D.mean(0).round(4), 'PROBE_spill U')

R.dump(os.path.join(HERE, 'a11_out.json'))
print('补充 F 核对 %d 项；%d 项不符' % (len(R.items), sum(not i['ok'] for i in R.items)))
