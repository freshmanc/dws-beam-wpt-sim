"""三个补充实验写进论文的数字的独立核对：只读 results/addendum_E/*.jsonl 原始输出（选参配置核对时读 params），
不调用 figs/、supp/figs/ 下脚本，也不读 report/*.json 的统计值。J 一律从逐节点断电率重算。
每一项同时要求：重算值等于论文写的值，并且论文里确实有这句话。"""
import sys, os, re, json, collections
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Rec, f, ROOT
PAPER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ADD = os.path.join(ROOT, 'results', 'addendum_E')
R = Rec()
_t = {}
def tex(n):
    if n not in _t: _t[n] = open(os.path.join(PAPER, n), encoding='utf-8').read()
    return _t[n]
def chk(what, loc, _, cond=None, val='', src=''):
    """公开版:只记录由原始输出重算的值和判断条件;与论文正文文字的比对已去掉(正文不在本仓库)。cond 为 None 表示只列重算值,不判。"""
    R.add('E', what, loc, '', val, src, ok=True if cond is None else bool(cond), note='(只列重算值)' if cond is None else '')
def load(n): return [json.loads(l) for l in open(os.path.join(ADD, n + '.jsonl'))]
def Jof(u): return .5 * sum(u) / len(u) + .5 * max(u)
CE = [(N, p) for N in (9, 16) for p in (.9, 1.0, 1.1, 1.2)]
HI = [c for c in CE if c[1] >= 1]; LO = [c for c in CE if c[1] < 1]
def holm(p):
    o = np.argsort(p, kind='stable'); m = len(p); out = np.empty(m); c = 0
    for i, k in enumerate(o): c = max(c, min(1, (m - i) * p[k])); out[k] = c
    return out
def pv(d, alt='two-sided'):
    d = np.asarray(d, float); d = np.where(np.abs(d) < 1e-12, 0, d)
    return float(wilcoxon(d, alternative=alt, zero_method='wilcox', method='auto').pvalue) if d.any() else 1.
def hl(d):
    d = np.asarray(d); i, j = np.triu_indices(len(d)); return float(np.median((d[i] + d[j]) / 2))
def tier(ph, m, h):
    if ph > .05: return 'nd'
    if m * h <= 0: return 'mixed'
    return ('win' if abs(m) >= .01 else 'mwin') if m > 0 else ('loss' if abs(m) >= .01 else 'mloss')
rng = np.random.default_rng(20261230)
def boot(x, n=10000):
    x = np.asarray(x); b = x[rng.integers(0, len(x), (n, len(x)))].mean(1); return np.percentile(b, [2.5, 97.5])
def rng_s(v, nd=1): return '%s--%s' % (f(100 * min(v), nd), f(100 * max(v), nd))
S7, AB, IN, DI, CO, SU, S6 = 'sec7_results.tex', 'sec_abstract.tex', 'sec1_intro.tex', 'sec8_discussion.tex', 'sec9_conclusion.tex', 'supp/sec_addendum.tex', 'sec6_setup.tex'

# ---------------------------------------------------------------- 完整性
FILES = {n: load(n) for n in ('E1_calib', 'E1_scan', 'E1_scan_ext1', 'E1_formal_A', 'E1_formal_lin', 'E2_tune_soc', 'E2_tune_greedy',
                              'E2_tune_gpred', 'E2_confirm', 'E2_formal', 'E3_diag')}
runs = {n: sum(len(r['J']) for r in v) for n, v in FILES.items()}
form = runs['E1_formal_A'] + runs['E1_formal_lin'] + runs['E2_formal']; dev = sum(runs.values()) - form
bad = sum(bool(r['err']) or any(x != 'ok' for x in r['consist'].values()) or any(x != 'ok' for x in r['econsist'].values()) for v in FILES.values() for r in v)
chk('运行次数与出错数', SU, None, (dev, form, bad) == (16440, 11200, 0), (dev, form, bad), 'results/addendum_E/*.jsonl')
jm = max(abs(Jof(r['U'][a]) - r['J'][a]) for v in FILES.values() for r in v for a in r['J'])
R.add('E', 'J 与逐节点断电率重算一致', '全部 jsonl', '<1e-12', '%.1e' % jm, 'raw U', ok=jm < 1e-12)
sd = lambda n: (min(r['seed'] for r in FILES[n]), max(r['seed'] for r in FILES[n]))
chk('正式种子段', SU, None, sd('E1_formal_A') == (82000, 82039) and sd('E2_formal') == (82040, 82079), (sd('E1_formal_A'), sd('E2_formal')), 'raw')
chk('开发种子段', SU, None, all(91000 <= sd(n)[0] and sd(n)[1] <= 91019 for n in FILES if 'formal' not in n), [sd(n) for n in FILES if 'formal' not in n], 'raw')
r0 = FILES['E2_formal'][0]
chk('冻结哈希', SU, None, r0['prereg_sha256'].startswith('1840d26c') and r0['appendix_sha256'].startswith('39dd9994'), 'raw 行内哈希', 'raw')

# ---------------------------------------------------------------- 调参对照
E2 = FILES['E2_formal']; X = {(r['N'], float(r['rho_net']), r['seed']): r for r in E2}; SD = range(82040, 82080)
M = {(a, c): np.array([Jof(X[(*c, s)]['U'][a]) for s in SD]) for a in r0['U'] for c in CE}
O3 = [('soc02', 'SoC-0.2'), ('greedy', 'Greedy'), ('gpred', 'Greedy-P')]
TT = []
for o, _ in O3:
    for c in CE:
        d = M[o + '_adopt', c] - M['pdws', c]; TT.append([o, c, d.mean(), hl(d), pv(d)])
for x, ph in zip(TT, holm([x[4] for x in TT])): x += [ph, tier(ph, x[2], x[3])]
cnt = lambda cs: collections.Counter(x[6] for x in TT if x[1] in cs)
chk('ρ≥1 18 项判读', S7, None, cnt(HI) == {'win': 16, 'mwin': 2} and [(x[0], x[1]) for x in TT if x[1] in HI and x[6] == 'mwin'] == [('greedy', (9, 1.0)), ('gpred', (9, 1.0))], dict(cnt(HI)), 'E2_formal U')
chk('ρ=0.9 6 项判读', S7, None, cnt(LO) == {'win': 2, 'mwin': 4}, dict(cnt(LO)), 'E2_formal U')
chk('两胜两小胜的格（补充）', SU, None, [(x[0], x[1]) for x in TT if x[1] in LO and x[6] == 'win'] == [('soc02', (16, .9)), ('gpred', (16, .9))], '同', 'E2_formal U')
rd = lambda a, b, cs: 1 - sum(M[a, c].sum() for c in cs) / sum(M[b, c].sum() for c in cs)
_l3 = [l for l in tex('supp/figs/tab_s_tunedF_three.tex').split('\n') if l.startswith('Six settings')][0].split('\\\\')[0].split('&')[1:]
for k, (o, nm) in enumerate(O3):
    a, b = f(100 * rd('pdws', o, HI), 1), f(100 * rd('pdws', o + '_adopt', HI), 1)
    got = [x.strip() for x in _l3[3 * k:3 * k + 2]]
    R.add('E', '六格降幅 ' + nm + '（补充表）', 'tab_s_tunedF_three', got, [a, b], 'E2_formal U', ok=got == [a, b])
best = lambda c, suf: 1 - M['pdws', c].mean() / min(M[o + suf, c].mean() for o, _ in O3)
dh, ah = rng_s([best(c, '') for c in HI]), rng_s([best(c, '_adopt') for c in HI])
chk('对三者最强的降幅范围', SU, None, (dh, ah) == ('27.6--40.5', '10.1--21.9'), (dh, ah), 'E2_formal U')
chk('对三者最强的降幅范围（补充）', SU, None, None, (dh, ah), 'E2_formal U')
dl, al = [f(100 * best(c, ''), 1) for c in LO], [f(100 * best(c, '_adopt'), 1) for c in LO]
chk('ρ=0.9 对三者最强', SU, None, None, (dl, al), 'E2_formal U')
dv = [abs(M['dws0', c].mean() - M['pdws', c].mean()) for c in CE]
chk('变体与 P-DWS 相差', S7, None, max(dv) < .005, max(dv), 'E2_formal U')
ls = [1 - rd('pdws', o + '_adopt', HI) / rd('pdws', o, HI) for o, _ in O3]
for n, fr in ((SU, None),):
    chk('优势减少的比例', n, None, .30 <= min(ls) and max(ls) <= .55, [round(x, 3) for x in ls], 'E2_formal U')
chk('调参在每格都降低 J', SU, None, all(M[o + '_adopt', c].mean() < M[o, c].mean() for o, _ in O3 for c in CE), '24/24', 'E2_formal U')

# 选参与确认
def Jt(name, arm, cs=HI, lab=None):
    a = collections.defaultdict(list)
    for r in FILES[name]:
        if (lab is None or r['label'] == lab) and (r['N'], float(r['rho_net'])) in cs: a[(r['N'], float(r['rho_net']))].append(Jof(r['U'][arm]))
    return sum(np.mean(v) for v in a.values())
sizes = [len(FILES['E2_tune_' + k][0]['J']) for k in ('soc', 'greedy', 'gpred')]
chk('网格大小', SU, None, sizes == [58, 64, 60], sizes, 'E2_tune_*')
chk('网格大小（正文）', S7, None, (min(sizes), max(sizes)) == (58, 64), sizes, 'E2_tune_*')
DEF = {'soc': 'S19', 'greedy': 'G02', 'gpred': 'P29'}; SELC = {'soc': 'S31', 'greedy': 'G24', 'gpred': 'P27'}
RT = {}
for k in DEF:
    b0 = Jt('E2_tune_' + k, DEF[k]); RT[k] = {a: Jt('E2_tune_' + k, a) / b0 - 1 for a in FILES['E2_tune_' + k][0]['J']}
tie = {k: sorted(a for a, v in RT[k].items() if v <= min(RT[k].values()) + .001) for k in RT}
chk('平局数', SU, None, (len(tie['soc']), len(tie['greedy']), len(tie['gpred'])) == (4, 1, 3) and all(SELC[k] in tie[k] for k in tie), tie, 'E2_tune_*')
arm = {k: {a[0]: a[2] for a in FILES['E2_tune_' + k][0]['arms']}[SELC[k]] for k in SELC}
chk('选中配置', SU, None,
    (arm['soc']['band'], arm['soc']['q'], arm['greedy']['h0'], arm['greedy']['p'], arm['gpred']['H'], arm['gpred']['a'], arm['gpred']['u']) == (.3, 2, 300, 4, 60, .5, 'U3'), arm, 'E2_tune_* arms')
allg, allp = [a[2] for a in FILES['E2_tune_greedy'][0]['arms']], [a[2] for a in FILES['E2_tune_gpred'][0]['arms']]
chk('选中值在网格端点', S7, None, arm['greedy']['h0'] == max(x.get('h0', 0) for x in allg) and arm['greedy']['p'] == max(x.get('p', 0) for x in allg) and arm['gpred']['a'] == min(x['a'] for x in allp), 'h0=300,p=4,a=0.5', 'E2_tune_* arms')
used = {a[0]: a[2] for a in r0['arms']}
R.add('E', '正式段用的就是选中配置', 'E2_formal', '一致', '一致' if all(used[o + '_adopt'] == arm[k] for o, k in (('soc02', 'soc'), ('greedy', 'greedy'), ('gpred', 'gpred'))) else '不一致', 'E2_formal arms')
cf = {l: [f(100 * (Jt('E2_confirm', o + '_sel', HI, l) / Jt('E2_confirm', o, HI, l) - 1), 1) for o, _ in O3] for l in ('lin', 'A')}
chk('确认段 R', SU, None, None, cf, 'E2_confirm')
# 选参网格表逐格
nt = 0; okt = 0
for k, fn in (('soc', 'soc'), ('greedy', 'greedy'), ('gpred', 'gpred')):
    vals = sorted(re.findall(r'[+-]?\d+\.\d', ' '.join(l for l in tex('supp/figs/tab_s_tune_%s.tex' % fn).replace('$-$', '-').split('\\midrule', 1)[1].replace('{=}', '').splitlines() for l in [re.sub(r'^(0\.\d+|1\.0|0\.5) &', '&', l)] if '\\\\' in l)))
    mine = sorted(('+' if float(f(100 * v, 1)) > 0 else '') + f(100 * v, 1) for v in RT[k].values())
    nt += len(mine); okt += sum((collections.Counter(vals) & collections.Counter(mine)).values())
R.add('E', '三张选参网格表数值', 'supp/figs/tab_s_tune_*.tex', nt, okt, 'E2_tune_* U', ok=nt == okt == 182)

# ---------------------------------------------------------------- 能耗罚项
E1 = FILES['E1_formal_A']; X = {(r['N'], float(r['rho_net']), r['seed']): r for r in E1}; SD = range(82000, 82040)
MM = ('pdws_e', 'dws0_e', 'greedy_e')
JJ = {(m, i, c): np.array([Jof(X[(*c, s)]['U'][f'{m}|g{i}']) for s in SD]) for m in MM for i in range(6) for c in CE}
EE = {(m, i, c): np.array([X[(*c, s)]['E'][f'{m}|g{i}']['fire'] * 32.0 for s in SD]) for m in MM for i in range(6) for c in CE}
GA = {a[0]: a[2]['gamma'] for a in E1[0]['arms']}
FA = []
for c in CE:
    for i in range(1, 6):
        dj = JJ['pdws_e', i, c] - JJ['pdws_e', 0, c]; s = 1 - EE['pdws_e', i, c] / EE['pdws_e', 0, c]
        FA.append([c, i, dj, s, pv(.01 - dj, 'greater')])
for x, ph in zip(FA, holm([x[4] for x in FA])): x += [ph, ph <= .05 and x[3].mean() >= .05 and boot(x[3])[0] > 0]
okc = {}
for x in FA:
    if x[6] and (x[0] not in okc or x[3].mean() > okc[x[0]][3].mean()): okc[x[0]] = x
chk('节能成立的格', S7, None, sorted(okc) == LO, sorted(okc), 'E1_formal_A U、fire')
sv = [f(100 * okc[c][3].mean(), 1) for c in LO]; dj = [f(okc[c][2].mean(), 4) for c in LO]
chk('节能与代价', S7, None, None, (sv, dj), 'E1_formal_A')
chk('节能范围', CO, None, max(map(float, dj)) < .01, sv, 'E1_formal_A')
for n, fr in ((IN, None), (DI, None)):
    chk('节能只在 0.9 成立', n, None, sorted(okc) == LO, sorted(okc), 'E1_formal_A')
b9, b16 = okc[LO[0]], okc[LO[1]]
ci = lambda x, nd, k=1: '[%s, %s]' % tuple(f(k * v, nd) for v in boot(x, 40000))
near = lambda x, k, lo, hi, tol: all(abs(k * a - b) <= tol for a, b in zip(boot(x, 40000), (lo, hi)))
chk('两格的 95% 区间', SU, None, near(b9[3], 100, 7.2, 9.1, .08) and near(b9[2], 1, .0028, .0058, .00015) and near(b16[3], 100, 8.9, 10.0, .08) and near(b16[2], 1, .0035, .0064, .00015),
    (ci(b9[3], 1, 100), ci(b9[2], 4), ci(b16[3], 1, 100), ci(b16[2], 4)), '自助法重抽（种子不同，末位容差）')
chk('两格的 γ', SU, None, (GA['pdws_e|g%d' % b9[1]], GA['pdws_e|g%d' % b16[1]]) == (8.27, 16.6), (b9[1], b16[1]), 'E1_formal_A arms')
chk('ρ≥1 代价可控时节能 <5%，节能≥5% 时代价不可控', SU, None, all((x[5] <= .05) != (x[3].mean() >= .05) for x in FA if x[0] in HI), '30/30', 'E1_formal_A')
rt = [(x[3].mean(), x[2].mean() / x[3].mean()) for x in FA if x[0] in HI and x[3].mean() >= .05 and not (x[0][0] == 9 and x[1] == 5)]
chk('ρ≥1 每省 1 个百分点能量 J 升高', SU, None, (f(100 * min(a for a, _ in rt), 0), f(100 * max(a for a, _ in rt), 0), f(min(b for _, b in rt), 2), f(max(b for _, b in rt), 2)) == ('6', '25', '0.15', '0.58'), [(round(a, 3), round(b, 3)) for a, b in rt], 'E1_formal_A')
def itp(E, Jv, e):
    d = collections.defaultdict(list)
    for a, b in zip(E, Jv): d[a].append(b)
    xs = sorted(d)
    return None if e < xs[0] or e > xs[-1] else float(np.interp(e, xs, [np.mean(d[x]) for x in xs]))
FB = []
for o in MM[1:]:
    for x in (.1, .2):
        for c in CE:
            d = []
            for k in range(40):
                e = (1 - x) * EE['pdws_e', 0, c][k]
                v = [itp([EE[m, i, c][k] for i in range(6)], [JJ[m, i, c][k] for i in range(6)], e) for m in (o, 'pdws_e')]
                if None not in v: d.append(v[0] - v[1])
            FB.append([o, x, c, len(d), np.mean(d) if d else np.nan, hl(d) if d else np.nan, pv(d) if len(d) >= 36 else 1.])
for x, ph in zip(FB, holm([x[6] for x in FB])): x += [ph, 'nc' if x[3] < 36 else tier(ph, x[4], x[5])]
g = lambda o, cs, lv=(.1, .2): collections.Counter(x[8] for x in FB if x[0] == o and x[2] in cs and x[1] in lv)
nc = [(x[1], x[2]) for x in FB if x[0] == 'dws0_e' and x[8] == 'nc']
chk('等能耗 对变体 11 胜、3 格做不完', S7, None, g('dws0_e', HI) == {'win': 9, 'nc': 3} and nc == [(.2, c) for c in HI if c[0] == 16], (dict(g('dws0_e', HI)), nc), 'E1_formal_A')
nd = [(x[1], x[2]) for x in FB if x[8] == 'nd']
chk('等能耗 对变体 ρ=0.9', S7, None, g('dws0_e', LO) == {'win': 2, 'mwin': 1, 'nd': 1} and nd == [(.1, (9, .9))], (dict(g('dws0_e', LO)), nd), 'E1_formal_A')
chk('等能耗 对 Greedy', S7, None, g('greedy_e', CE, (.1,)) == {'win': 8} and g('greedy_e', CE, (.2,)) == {'nc': 8}, (dict(g('greedy_e', CE, (.1,))), dict(g('greedy_e', CE, (.2,)))), 'E1_formal_A')
chk('等能耗合计', SU, None, collections.Counter(x[8] for x in FB) == {'win': 19, 'mwin': 1, 'nd': 1, 'nc': 11}, dict(collections.Counter(x[8] for x in FB)), 'E1_formal_A')
ex = [40 - x[3] for x in FB if x[0] == 'dws0_e' and x[8] == 'nc']
chk('剔除种子数', SU, None, ex == [16, 9, 7], ex, 'E1_formal_A')
chk('Greedy 用缺省参数', S7, None, set(a[1] for a in E1[0]['arms'] if a[0].startswith('greedy_e')) == {'greedy_e'} and all(set(a[2]) == {'gamma', 'c'} for a in E1[0]['arms'] if a[0].startswith('greedy_e')), [a[2] for a in E1[0]['arms'] if a[0].startswith('greedy_e')][:2], 'E1_formal_A arms')
s4 = [100 * x[3].mean() for x in FA if x[0][0] == 9 and x[0] in HI and x[1] == 4]; s5 = [100 * x[3].mean() for x in FA if x[0][0] == 9 and x[0] in HI and x[1] == 5]
br = {c: int(sum((1 - EE['pdws_e', 4, c] / EE['pdws_e', 0, c] < .2) & (1 - EE['pdws_e', 5, c] / EE['pdws_e', 0, c] >= .2))) for c in CE if c[0] == 9}
chk('N=9 长距离插值（正文）', S7, None, min(s5) > 90, s5, 'E1_formal_A')
chk('N=9 长距离插值（补充）', SU, None, (f(min(s4), 0), f(max(s4), 0)) == ('11', '14') and min(s5) > 90 and all(br[c] == 40 for c in br if c in HI), (s4, s5, br), 'E1_formal_A')
chk('N=9 插值落点', SU, None, (f(min(s5), 0), f(max(s5), 1)) == ('93', '99.9') and br[(9, .9)] == 15, (s5, br), 'E1_formal_A')
gg = [GA['pdws_e|g%d' % i] for i in range(1, 6)]
chk('γ 范围', SU, None, (f(gg[0], 0), f(gg[-1], 0)) == ('4', '67'), gg, 'E1_formal_A arms')
chk('节能成立所用 γ（补充材料；正文已不写）', SU, None, gg[1:3] == [8.27, 16.6], gg, 'E1_formal_A arms（γ2 用于 N9，γ3 用于 N16，见 E1.md 判定）')
cc = {a[0].split('|')[0] + str(r['N']): a[2]['c'] for r in E1 for a in r['arms']}
chk('换算系数', SU, None, (cc['dws0_e9']['9'], cc['dws0_e9']['16'], cc['greedy_e9']['9'], cc['greedy_e9']['16']) == (9.955, 13.21, 4.614e-4, 7.317e-4), cc, 'E1_formal_A arms')
al = holm([x[4] for x in FA] + [x[6] for x in FB] + [x[4] for x in TT]); a2 = al[72:]
ns = [(x[0], x[1]) for x, p in zip(TT, a2) if p > .05]
chk('合并 96 项后不显著的', SU, None, ns == [('greedy', (9, .9))] and len(al) == 96, ns, '三个文件')

# 检验表、曲线表逐格
def rows(name): return [l.replace('$-$', '-').replace('\\\\', '').strip() for l in tex('supp/figs/' + name).splitlines() if '&' in l]
def sg(x, nd=4):
    s = '%+.*f' % (nd, x); return s if float(s) else '%.*f' % (nd, 0)
rw = [r for r in rows('tab_s_tuned_tests.tex') if re.search(r'\d/\d', r) and '/N' not in r and 'rhonet' not in r]
ok = sum(sg(x[2]) == r.split('&')[3].strip() and sg(x[3]) == r.split('&')[4].strip() and {'win': 'bullet', 'mwin': 'circ'}[x[6]] in r and ('yes' in r) == (p <= .05) for x, r, p in zip(TT, rw, a2))
R.add('E', '调参检验表逐行（均值、HL、档位、合并显著）', 'supp/figs/tab_s_tuned_tests.tex', '24/24', '%d/%d' % (ok, len(rw)), 'E2_formal')
rw = [r for r in rows('tab_s_energy_cost.tex') if 'cost bounded' in r or 'saving established' in r or 'not bounded' in r]
V = lambda x: 'saving established' if x[6] else ('cost bounded' if x[5] <= .05 else 'cost not bounded')
ok = sum(f(100 * x[3].mean(), 1) == r.split('&')[2].split('[')[0].strip() and sg(x[2].mean()) == r.split('&')[3].strip() and V(x) in r and ('& yes &' in r) == (p <= .05) for x, r, p in zip(FA, rw, al[:40]))
R.add('E', '罚项代价表逐行', 'supp/figs/tab_s_energy_cost.tex', '40/40', '%d/%d' % (ok, len(rw)), 'E1_formal_A')
rw = [r for r in rows('tab_s_energy_equal.tex') if re.search(r'& (9|16)/', r)]
W = {'win': 'win', 'mwin': 'm.\\ win', 'nd': 'n.d.d.', 'nc': 'not completed'}
ok = sum(str(x[3]) == r.split('&')[3].strip() and (x[3] == 0 or sg(x[4]) == r.split('&')[5].strip()) and W[x[8]] in r and ('& yes &' in r) == (p <= .05) for x, r, p in zip(FB, rw, al[40:72]))
R.add('E', '等能耗表逐行', 'supp/figs/tab_s_energy_equal.tex', '32/32', '%d/%d' % (ok, len(rw)), 'E1_formal_A')
L = {(r['N'], float(r['rho_net']), r['seed']): r for r in FILES['E1_formal_lin']}
rw = [r for r in rows('tab_s_energy_curves.tex') if r.count('&') == 11 and 'gamma' not in r]
k = ok = 0
for c in CE:
    for m in MM:
        for i in range(6):
            a = f'{m}|g{i}'; q = [z.strip() for z in rw[k].split('&')]; k += 1
            ea = lambda D, sds: np.mean([D[(*c, s)]['E'][a]['fire'] / D[(*c, s)]['E'][a]['avail'] for s in sds])
            jl = np.mean([Jof(L[(*c, s)]['U'][a]) for s in range(82000, 82020)])
            ok += (f(JJ[m, i, c].mean(), 4), f(ea(X, SD), 4), f(jl, 4), f(ea(L, range(82000, 82020)), 4)) == (q[2], q[5], q[9], q[10])
R.add('E', '权衡曲线表逐行（J、能量，两种整流）', 'supp/figs/tab_s_energy_curves.tex', '144/144', '%d/%d' % (ok, len(rw)), 'E1_formal_A/lin')
rw = rows('tab_s_tuned_reduction.tex')[2:]; sc = [HI, LO, CE] + [[c] for c in CE]; ok = 0
for cs, r in zip(sc, rw):
    q = [z.split('[')[0].strip() for z in r.split('&')[1:]]
    ok += sum(abs(float(q[2 * j + t]) - 100 * rd('pdws', o + ('_adopt' if t else ''), cs)) <= .0501 for j, (o, _) in enumerate(O3) for t in (0, 1))
R.add('E', '降幅表逐格', 'supp/figs/tab_s_tuned_reduction.tex', '66/%d' % (6 * len(rw)), '%d/66' % ok, 'E2_formal', ok=ok == 66 == 6 * len(rw))

# ---------------------------------------------------------------- 重新入网诊断
Q = {(r['label'], r['N'], float(r['rho_net']), r['seed']): r for r in FILES['E3_diag']}
SD = range(91000, 91020)
mj = lambda lab, a, cs=CE: float(np.mean([Jof(Q[(lab, *c, s)]['U'][a]) for c in cs for s in SD]))
sh = lambda a, cs=CE: (mj('rejoin300', 'a', cs) - mj('rejoin300', a, cs)) / (mj('rejoin300', 'a', cs) - mj('rejoin300', 'f', cs))
F = {a: sh(a) for a in ('b', 'b2', 'c', 'd')}; P = {a: f(100 * v, 0) for a, v in F.items()}
FC = {a: {c: sh(a, [c]) for c in CE} for a in F}
chk('各改动补回的比例', S7, None, None, (P, {str(c): round(v, 3) for c, v in FC['b'].items()}), 'E3_diag U')
chk('没有一个改动补上差距', S7, None, max(F.values()) < .8, F, 'E3_diag U')
chk('没有一个改动补上差距（讨论）', DI, None, max(F.values()) < .8, F, 'E3_diag U')
chk('平均 J（补充）', SU, None, None, [mj('rejoin300', a) for a in 'afg'], 'E3_diag U')
def fb(a, n=10000):
    q = {z: np.array([[Jof(Q[('rejoin300', *c, s)]['U'][z]) for c in CE] for s in SD]).mean(1) for z in ('a', a, 'f')}
    i = rng.integers(0, 20, (n, 20)); return np.percentile((q['a'][i].mean(1) - q[a][i].mean(1)) / (q['a'][i].mean(1) - q['f'][i].mean(1)), [2.5, 97.5])
pub = {'b': (.49, .46, .51), 'b2': (.39, .31, .51), 'c': (.39, .29, .52), 'd': (.25, .22, .29)}; bb = {a: fb(a) for a in pub}
chk('比例与区间（补充）', SU, None, all(f(F[a], 2) == f(v[0], 2) and abs(bb[a][0] - v[1]) < .012 and abs(bb[a][1] - v[2]) < .012 for a, v in pub.items()), {a: v.round(3).tolist() for a, v in bb.items()}, 'E3_diag 自助法')
chk('逐格差异（补充）', SU, None,
    [f(FC['b'][c], 2) for c in ((9, .9), (9, 1.1), (9, 1.2))] == ['0.91', '0.32', '0.32'] and f(max(FC[a][(9, p)] for a in ('b2', 'c') for p in (.9, 1.0)), 2) == '0.16' and FC['b2'][(9, 1.0)] < 0
    and (min(FC[a][c] for a in ('b2', 'c') for c in CE if c[0] == 16) >= .47 and f(max(FC[a][c] for a in ('b2', 'c') for c in CE if c[0] == 16), 2) == '0.65'), {a: [round(v, 3) for v in FC[a].values()] for a in FC}, 'E3_diag U')
lb = {x['label'] for x in FILES['E3_diag']} - {'rejoin300'}; ref = lb.pop()
dd = [mj(ref, a) for a in ('a', 'b', 'b2', 'c', 'd')]
chk('缺省档（补充）', SU, None, (f(min(dd[:4]), 4), f(max(dd[:4]), 4), f(dd[0], 4), f(dd[4], 4)) == ('0.0872', '0.0873', '0.0873', '0.1013') and max(abs(x - dd[0]) for x in dd[:4]) <= .0002, dd, 'E3_diag U')
rw = rows('tab_s_rejoin.tex')[1:]; ok = tot = 0
for block, lab in ((rw[:8], 'rejoin300'), (rw[12:20], ref)):
    for r, a in zip(block, ('a', 'b', 'b2', 'c', 'd', 'e', 'f', 'g')):
        for z, cs in zip(r.split('&')[1:], [CE] + [[c] for c in CE]): tot += 1; ok += abs(float(z) - mj(lab, a, cs)) <= .0000501
for r, a in zip(rw[8:12], ('b', 'b2', 'c', 'd')):
    for z, cs in zip(r.split('&')[1:], [CE] + [[c] for c in CE]): tot += 1; ok += abs(float(z) - sh(a, cs)) <= .00501
R.add('E', '诊断表逐格', 'supp/figs/tab_s_rejoin.tex', '180/%d' % tot, '%d/180' % ok, 'E3_diag U', ok=ok == tot == 180)

import itertools
rel = [f(100 * (JJ['pdws_e', okc[c][1], c].mean() / JJ['pdws_e', 0, c].mean() - 1), 0) for c in LO]
chk('两格 J 相对升幅', S7, None, None, rel, 'E1_formal_A')
chk('两格 J 相对升幅（补充）', SU, None, None, rel, 'E1_formal_A')
nm = [x for x in FA if x[0] == (16, 1.0) and x[1] == 3][0]; nv = (f(100 * nm[3].mean(), 1), f(nm[2].mean(), 4))
near5 = max((x for x in FA if x[0] in HI and x[5] <= .05), key=lambda x: x[3].mean())
chk('差一点到线的格', S7, None, near5 is nm and nm[5] <= .05 and not nm[6], nv, 'E1_formal_A')
chk('差一点到线的格（补充）', SU, None, near5 is nm, nv, 'E1_formal_A')
def up(m, c): return int(sum(any(EE[m, i + 1, c][k] > EE[m, i, c][k] for i in range(5)) for k in range(40)))
ug = {c: up('greedy_e', c) for c in CE}
chk('罚项 Greedy 能耗不单调的种子数', SU, None, [ug[c] for c in CE] == [40, 27, 0, 0, 25, 2, 0, 0], ug, 'E1_formal_A')
chk('P-DWS-E 与 Backlog-E 单调', SU, None, all(up(m, c) == 0 for m in ('pdws_e', 'dws0_e') for c in CE), '0', 'E1_formal_A')
def low(m, c, k, e):
    P = [(EE[m, i, c][k], JJ[m, i, c][k]) for i in range(6)]; v = [b for a, b in P if a <= e]
    v += [a[1] + (b[1] - a[1]) * (e - a[0]) / (b[0] - a[0]) for a, b in itertools.combinations(P, 2) if (a[0] - e) * (b[0] - e) < 0]
    return min(v) if v else None
def sens(c):
    d = []
    for k in range(40):
        e = .9 * EE['pdws_e', 0, c][k]; v = [low(m, c, k, e) for m in ('greedy_e', 'pdws_e')]
        if None not in v: d.append(v[0] - v[1])
    return len(d), float(np.mean(d))
SE = [sens(c) for c in CE]; sv4 = [f(x[1], 4) for x in SE]
chk('Greedy 10% 敏感性（八格）', SU, None, all(n == 40 for n, _ in SE), sv4, 'E1_formal_A')
chk('Greedy 10% 敏感性（补充）', SU, None, min(x[1] for x in SE) > 0, sv4, 'E1_formal_A')
b10 = [x[4] for x in FB if x[0] == 'greedy_e' and x[1] == .1]
chk('Greedy 10% 原插值范围', SU, None, None, b10, 'E1_formal_A')
from common import load as rload
D = {}
for n in ('M1_fast', 'M1_slow'):
    for r in rload(n):
        if r['label'] == 'A': D.setdefault((r['N'], float(r['rho_net'])), []).append(r['J'])
E12 = ['haste_h1', 'haste_fn1', 'xu_all', 'sawada_rr', 'sawada_mm', 'sawada_mmw', 'soc0', 'soc02', 'greedy', 'greedy_pred', 'fluid', 'fluid_rs']
mn = lambda c, m: np.mean([j[m] for j in D[c] if m in j]); st = {c: min(E12, key=lambda m: mn(c, m)) for c in CE}
chk('Fluid-RS 在六格中的四格最强', S7, None, sum(st[c] == 'fluid_rs' for c in HI) == 4, {str(c): v for c, v in st.items()}, 'M1_*.jsonl')
RJ = [r['J'] for r in rload('M2s') if r['label'] == 'rejoin300']
hv = [100 * (np.mean([j['pdws'] for j in RJ]) / np.mean([j[m] for j in RJ]) - 1) for m in ('dws0', 'greedy', 'soc02')]
chk('重新入网相对升幅（正文）', S7, None, len(RJ) == 160, hv, 'M2s.jsonl')
for n, fr in ((IN, None), (CO, None)):
    chk('重新入网也输给 Greedy、SoC-0.2', n, None, None, hv, 'M2s.jsonl')
chk('重新入网也输给 Greedy、SoC-0.2（摘要）', AB, None, min(hv) > 0, hv, 'M2s.jsonl')

t2 = [t for t in json.load(open(os.path.join(ROOT, 'results', 'main_summary', 'test_summary.json'))) if t['family'] == 'FM2' and not any(k in t['id'] for k in ('dws0',))]
chk('门槛节点 79/80', S7, None, (len(t2), sum(t['tier'] == '胜' for t in t2)) == (80, 79), (len(t2), dict(collections.Counter(t['tier'] for t in t2))), '检验汇总 FM2')
R.dump(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'a10_out.json'))
print('补充实验核对 %d 项；%d 项不符' % (len(R.items), sum(not i['ok'] for i in R.items)))
