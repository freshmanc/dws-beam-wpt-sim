"""补充材料 S19 节（常数、小对照、求解器核查）的数字的独立核对。来源写在 source 里：
  常数 = 重跑 analysis/theory_constants/recompute_consts.py（不跑仿真）；
  原始 = analysis/exact_maximization/out、results/main、results/small_instances_rerun 的逐时隙/逐实例输出，在这里重算；
  日志 = analysis/solver_check/logs（逐时隙中间数据没有放进包，只能核到日志）。
公开版：论文正文不在本仓库，与正文逐句的比对已去掉；两张表和各段引用的数字写在脚本里作期望值。不跑仿真。"""
import sys, os, re, json, io, contextlib, runpy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import Rec, f, ROOT
AN = os.path.join(ROOT, 'analysis'); O = os.path.join(AN, 'exact_maximization', 'out'); LG = os.path.join(AN, 'solver_check', 'logs')
R = Rec(); X, S5, S7, PR = 'supp/sec_proofs_ext.tex', 'sec5_method.tex', 'sec7_results.tex', 'supp/sec_proofs.tex'
def chk(what, loc, want, got, cond=True, src='常数'):
    """want：论文里引用的数字（字符串）；got：这里重算并按同样位数舍入的数字；cond：附加条件。"""
    want, got = want.split(), [str(x) for x in got]; R.add('S19', what, loc, ' '.join(want), ' '.join(got), src, ok=want == got and bool(cond))
def cond(what, loc, ok, val='', src='常数'): R.add('S19', what, loc, '条件成立', val, src, ok=bool(ok))
log = lambda n: open(os.path.join(LG, n), encoding='utf-8').read()

# ================================================================ 一、常数：重跑脚本
buf = io.StringIO()
with contextlib.redirect_stdout(buf): G = runpy.run_path(os.path.join(AN, 'theory_constants', 'recompute_consts.py'))
cond('重跑输出与所附输出逐字相同', 'recompute_consts.out', buf.getvalue() == open(os.path.join(AN, 'theory_constants', 'recompute_consts.out'), encoding='utf-8').read())
RAW, unpack, tight, vmax, storage, deffam = (G[k] for k in ('R', 'unpack', 'tight', 'vmax', 'storage', 'default_family'))
U = {K: [unpack(r) for r in RAW if r['K'] == K] for K in (20, 40)}; LAM = .5
m_ = lambda v: float(np.mean(v)); k3 = lambda v: '%d' % int(round(v, -2))
def sizes(K, kind, Gb, chi):
    if kind == 'def': return [deffam(*x) for x in U[K]]
    if kind == 'thm': return [storage(x[4] * (1 + chi) + 32 * K, *x[:4], chi) for x in U[K]]
    return [storage(sum(tight(x[0], x[1], chi)) + Gb * K, *x[:4], chi) for x in U[K]]
def hor(K, z): return [LAM * (V * LAM / x[2] + 1) + a for (V, a), x in zip(z, U[K])]          # 1/T 项乘 T（秒）
# 补充材料的储能表：行名、参数、单位；期望值依次为 K=20 的 V、储能（范围）、时长，K=40 的同三项
TAB = [('定理 1，默认族，χ=4', 'def', 32, 4., 3600, 10, '34400 287(223-374) >=2910 42500 355(285-439) >=3600'),
       ('定理 1，μ=0，V_max，χ=4', 'thm', 32, 4., 60, 1, '33700 132(93-189) >=64 41200 165(121-226) >=81'),
       ('定理 1，μ=0，V_max，χ=20', 'thm', 32, 20., 60, 1, '121100 95(63-141) >=167 132000 106(71-154) >=189'),
       ('改紧常数，Ḡ=32，χ=4', 'tight', 32, 4., 60, 0, '9600 38(33-43) 18 17300 69(61-79) 34'),
       ('改紧常数，Ḡ=32，χ=20', 'tight', 32, 20., 60, 0, '19300 15(12-19) 27 30300 24(20-30) 43'),
       ('改紧常数，Ḡ=0，χ=4', 'tight', 0, 4., 60, 0, '3200 13(10-16) 6 4500 18(14-23) 9'),
       ('改紧常数，Ḡ=0，χ=20', 'tight', 0, 20., 60, 0, '12900 10(8-13) 18 17500 14(11-18) 25')]
H1 = {}; SV = {}
for i, (nm, kind, Gb, chi, un, ge, want) in enumerate(TAB):
    out = []
    for K in (20, 40):
        z = sizes(K, kind, Gb, chi); s = [b / un for _, b in z]; h = [q / 360 for q in hor(K, z)]; SV[i, K] = s; H1[i, K] = m_(hor(K, z)) / 3600
        out += [k3(m_([a for a, _ in z])), '%.0f(%.0f-%.0f)' % (m_(s), min(s), max(s)), ('>=' if ge else '') + '%.0f' % (round(m_(h), -1) if ge == 10 else m_(h))]
    chk('储能表：' + nm, X, want, out)
b = lambda K, i, chi=1.: m_([x[4] if i == 0 else tight(x[0], x[1], chi)[i - 1] for x in U[K]])
chk('B1、B1′、B2′ 均值', X, '546 80 568 121 60 81', ['%.0f' % v for v in (b(20, 0), b(20, 1), b(40, 0), b(40, 1), b(20, 2), b(40, 2))])
chk('1 小时的 1/T 项（第 4、5 行，各行最小）', X, '1.83 3.39 2.65 4.33 0.61', ['%.2f' % v for v in (H1[3, 20], H1[3, 40], H1[4, 20], H1[4, 40], min(H1.values()))])
mr = [min(r['emax_over_d_min'] for r in RAW if r['K'] == K) for K in (20, 40)]; chk('ē/d 最小值', X, '4.00 2.82', ['%.2f' % v for v in mr], min(mr) >= 2)
rt = lambda a, c: [m_(SV[a, K]) / m_(SV[c, K]) for K in (20, 40)]; r4, r20 = rt(1, 3), rt(2, 4)
chk('改紧再降的倍数', X, '2.4 3.5 4.3 6.2', ['%.1f' % v for v in (min(r4), max(r4), min(r20), max(r20))])
hr = [m_([q / 360 for q in hor(K, sizes(K, 'tight', 32, c))]) for c in (4., 20.) for K in (20, 40)]; chk('保留奖励时的时长范围', X, '18 43', ['%.0f' % min(hr), '%.0f' % max(hr)])
cond('只换参数约 2–3 小时', X, all(2 <= m_(SV[1, K]) / 60 <= 3 for K in (20, 40)), [m_(SV[1, K]) / 60 for K in (20, 40)])
mul = lambda K, chi: m_([2 * (1 + chi) * x[0] * x[1] / sum(tight(x[0], x[1], chi)) for x in U[K]])
chk('马尔可夫附加项倍数（χ=20、4）', X, '4.6 4.9 4.4 4.5', ['%.1f' % mul(K, c) for c in (20., 4.) for K in (20, 40)])
mk = lambda K, tau: m_([storage(sum(tight(x[0], x[1], 20.)) + 32 * K + 2 * tau * 21 * x[0] * x[1], *x[:4], 20.)[1] for x in U[K]]) / 3600
chk('马尔可夫储能（分钟；τ=10、300 为小时）', X, '15 24 8.0 11.7 232 340', ['%.0f' % m_(SV[4, 20]), '%.0f' % m_(SV[4, 40]), '%.1f' % mk(20, 10), '%.1f' % mk(40, 10), '%.0f' % mk(20, 300), '%.0f' % mk(40, 300)])
lt = lambda K, chi, Gb=32: m_([(sum(tight(x[0], x[1], chi)) + Gb * K) / vmax(300, x[1], x[2], x[3], chi) for x in U[K]])
lim = lambda K: m_([K * (x[1] - 1) * x[3] / (2 * (300 * x[2] - x[1])) for x in U[K]])
chk('300 秒储能的长期项与极限', X, '0.79 1.42 0.20 0.27', ['%.2f' % v for v in (lt(20, 4.), lt(40, 4.), lim(20), lim(40))], abs(lt(20, 1e7) - lim(20)) < 1e-3 and abs(lt(40, 1e7) - lim(40)) < 1e-3)
def fin(K, Gb):
    o = []
    for k, g, nm, c, _ in U[K]:
        best = 9e9
        for x in np.logspace(-1, 5, 241):
            vm = vmax(300, g, nm, c, x)
            if vm <= 0: continue
            S = sum(tight(k, g, x, 1 + 300 / 3600)) + Gb * min(k * g, k * (1 + 300 / 3600)); V = np.geomspace(vm * 1e-5, vm, 400); best = min(best, float((S / V + LAM * (V * LAM / nm + 1) / 3600 + 300 / 3600).min()))
        o.append(best)
    return m_(o)
chk('T=3600 的差距', X, '0.92 1.26 0.50 0.63', ['%.2f' % fin(K, g) for g in (32, 0) for K in (20, 40)], src='常数（V 改用网格搜索）')
chk('正文：储能（分钟）、时长（小时）、V', S5, '38 69 18 34 9600 17300', ['%.0f' % m_(SV[3, K]) for K in (20, 40)] + ['%.0f' % v for v in hr[:2]] + [k3(m_([a for a, _ in sizes(K, 'tight', 32, 4.)])) for K in (20, 40)], min(m_(SV[0, K]) for K in (20, 40)) > 200)
# 曲线
def curve(em, ph, s, m):
    a = 10 * s / np.log(10); c = 10 ** (ph / 10); un = lambda p: em * p / (1 + (c / p) ** a); lo, hi = 1., 1e3
    for _ in range(200): mid = (lo + hi) / 2; lo, hi = (mid, hi) if un(mid) < m else (lo, mid)
    return a, hi, lambda p: min(un(p), m)
CUR = G['CUR']; a1, p1, f1 = curve(*CUR['main']); a2, p2, f2 = curve(*CUR['second'])
chk('曲线指数与封顶点', X, '0.643 50.0 0.669 31.6', ['%.3f' % a1, '%.1f' % p1, '%.3f' % a2, '%.1f' % p2], max(a1, a2) < 1)
chk('反例增益', X, '2.813 6.071 3.258', ['%.3f' % v for v in (f1(5.37), f1(10.74), f1(10.74) - f1(5.37))], f1(10.74) > 2 * f1(5.37))
chk('贪心比例可很小', X, '0.42', ['%.2f' % (9 * f1(.1) / f1(.9))])
seg = re.findall(r'eps=([0-9.]+): segments .*?geometric (\d+), longest (\d+)', buf.getvalue())
chk('分段数（误差、几何、最长）', X, '0.05 19 13 0.01 42 28 0.05 19 13 0.01 42 29', [v for q in seg for v in q])

# ================================================================ 二、小对照：原始逐时隙输出
SE = {91000: .9, 91001: 1.0, 91002: 1.1, 91003: 1.2}; J = lambda r, s, m, d='main': json.load(open('%s/%s/%s_%s_%s.json' % (O, d, r, s, m)))
D = {(s, m): J('xiaoA', s, m) for s in SE for m in ('greedy', 'gtrue', 'bnb', 'frozen')}; CK = {s: J('xiaoA', s, 'chk', 'milpchk') for s in SE}
hull = {}
for l in log('b4_hull.out').split('\n'):
    q = re.match(r'slots_xiaoA_(\d+)\.npz (\S+ \S+) .*?贪心/真最优 最小([\d.]+) .*?均([\d.]+) \| 贪心/上界 最小([\d.]+) .*?中([\d.]+) \| 上界/真最优 最小([\d.]+) 最大([\d.]+) \| 上界<真最优\(1e-7\) (\d+)', l)
    if q: hull[int(q[1]), q[2]] = [float(v) for v in q.groups()[2:]]
V12, V16 = 'scipy 1.12.0', 'highspy 1.16.1'; assert len(hull) == 8
rat = lambda recs, k='g': np.array([z[k] / z['opt'] for z in recs if z['opt'] > 0])
gr = {s: rat(CK[s]['rec']) for s in SE}; ex = {s: rat(D[s, 'bnb']['rec']) for s in SE}; Jv = {}
for s in SE:
    for m in ('greedy', 'gtrue', 'bnb'): u = np.array(D[s, m]['U']); Jv[s, m] = (.5 * u.mean() + .5 * u.max(), u.mean(), u.max())
dm = max(abs(Jv[s, m][0] - D[s, m]['J']) for s, m in Jv); cond('J 与逐节点断电率重算一致（<1e-12）', 'out/main', dm < 1e-12, '%.1e' % dm, '原始')
cond('种子与负载、代码版本、N、K', 'out/main', {s: D[s, 'bnb']['rho'] for s in SE} == SE and {(d['code_sha'], d['N'], d['K']) for d in D.values()} == {('a2a4f352f7ba', 9, 20)}, {d['code_sha'] for d in D.values()}, '原始')
# 补充材料的对照表：J、平均断电、最大断电；第一行另有贪心对上界、对最优的最小比值
EXACT = {(91000, 'greedy'): '0.00000 0.00000 0.00000 0.750 0.929', (91000, 'gtrue'): '0.00000 0.00000 0.00000', (91000, 'bnb'): '0.00000 0.00000 0.00000',
         (91001, 'greedy'): '0.08122 0.07572 0.08671 0.844 0.980', (91001, 'gtrue'): '0.08106 0.07560 0.08652', (91001, 'bnb'): '0.08062 0.07534 0.08591',
         (91002, 'greedy'): '0.05807 0.05225 0.06388 0.794 0.909', (91002, 'gtrue'): '0.05888 0.05163 0.06613', (91002, 'bnb'): '0.05715 0.05063 0.06366',
         (91003, 'greedy'): '0.04085 0.03582 0.04587 0.900 0.982', (91003, 'gtrue'): '0.03978 0.03572 0.04384', (91003, 'bnb'): '0.03854 0.03448 0.04260'}
for (s, m), want in EXACT.items():
    chk('对照表 %d %s' % (s, {'greedy': '现有贪心', 'gtrue': '真曲线贪心', 'bnb': '精确'}[m]), X, want, ['%.5f' % v for v in Jv[s, m]] + (['%.3f' % hull[s, V12][2], '%.3f' % gr[s].min()] if m == 'greedy' else []), src='原始；上界一格取日志 b4_hull')
S3 = (91001, 91002, 91003); ch = lambda s, a, b_: 100 * (Jv[s, a][0] / Jv[s, b_][0] - 1); dj = [Jv[s, 'greedy'][0] - Jv[s, 'bnb'][0] for s in S3]
chk('精确版对现有贪心（降幅 %、绝对差）', X, '0.73 1.59 5.64 0.0006 0.0023', ['%.2f' % -ch(s, 'bnb', 'greedy') for s in S3] + ['%.4f' % min(dj), '%.4f' % max(dj)], Jv[91000, 'bnb'][0] == Jv[91000, 'greedy'][0] == 0, '原始')
chk('真曲线贪心对现有贪心（%）', X, '-0.20 +1.40 -2.61', ['%+.2f' % ch(s, 'gtrue', 'greedy') for s in S3], src='原始')
chk('精确版对真曲线贪心（降幅 %）', X, '0.54 2.95 3.11', ['%.2f' % -ch(s, 'bnb', 'gtrue') for s in S3], src='原始')
mg = [gr[s].mean() for s in SE]; lo, hi = min(g.min() for g in gr.values()), max(g.min() for g in gr.values())
chk('逐时隙比值：均值范围、最小、沿精确版轨迹最小', X, '0.998 0.999 0.909 0.908', ['%.3f' % v for v in (min(mg), max(mg), lo, min(e.min() for e in ex.values()))], src='原始')
same = [J(r, s, 'greedy')['sched_sha'] == J(r, s, 'frozen')['sched_sha'] and J(r, s, 'greedy')['U'] == J(r, s, 'frozen')['U'] for r in ('xiaoA', 'lin') for s in SE] + [CK[s]['sched_sha'] == D[s, 'frozen']['sched_sha'] for s in SE]
npy = [np.array_equal(*(np.load('%s/main/sched_%s_%d_%s.npy' % (O, r, s, m)) for m in ('greedy', 'frozen'))) for r in ('xiaoA', 'lin') for s in SE]
cond('新驱动配原贪心与冻结代码逐位相同', X, all(same) and all(npy), '%d 条排程' % len(same), '原始')
ll = [(abs(z['opt'] - z['g']) / z['opt'], z['same']) for s in SE for z in J('lin', s, 'chk')['rec'] if z['opt'] > 0]; cond('线性整流：精确最优等于贪心值', 'out/main', max(a for a, _ in ll) == 0 and all(c for _, c in ll), len(ll), '原始')
chk('与独立重算日志的比值一致', 'logs/b4_hull.out', ' '.join('%.4f' % hull[s, V12][0] for s in SE), [f(gr[s].min(), 4) for s in SE], src='原始对日志')
chk('上界高出最优的幅度（%）', X, '3.5 32.8', ['%.1f' % (100 * (min(h[4] for h in hull.values()) - 1)), '%.1f' % (100 * (max(h[5] for h in hull.values()) - 1))], src='日志 b4_hull')
chk('正文：两种比值与幅度', S5, '0.750 0.844 0.794 0.900 0.909 0.982 0.0023 5.6', [f(hull[s, V12][2], 3) for s in SE] + ['%.3f' % lo, '%.3f' % hi, '%.4f' % max(dj), '%.1f' % max(-ch(s, 'bnb', 'greedy') for s in S3)], src='原始；日志')
tm = [np.mean([x['s'] for x in D[s, 'bnb']['rec']]) * 1e3 for s in SE]; tx = max(x['s'] for s in SE for x in D[s, 'bnb']['rec']) * 1e3
chk('精确求解用时（ms）', X, '0.23 0.25 6.1', ['%.2f' % min(tm), '%.2f' % max(tm), '%.1f' % tx], all(len(D[s, 'bnb']['rec']) == 3910 for s in SE), '原始')
fl = [re.findall(r'实例 (\d+) 组合 \d+ 分支定界对穷举最大相对差 ([\d.e+-]+);', log(n + '.out'))[-1] for n in ('a1_small', 'a1_real', *('full_%d' % s for s in SE))]
chk('分支定界对穷举（小、五台、完整、合计、最大差）', X, '2000 848 32 2880 5.0e-16', [fl[0][0], fl[1][0], sum(int(a) for a, _ in fl[2:]), sum(int(a) for a, _ in fl), '%.1e' % max(float(v) for _, v in fl)], src='日志 a1_small、a1_real、full_*')
rows = [l.split() for l in open(os.path.join(AN, 'exact_maximization', 'logs', 't_full.log'), encoding='utf-8') if ' 组合 ' in l]
cond('另一份独立穷举（完整 9 台 20 节点）', 'logs/t_full.log', len(rows) == 143 and max(abs(float(l[5]) - float(l[7])) / float(l[5]) for l in rows) < 5e-16, (len(rows), sum(int(l[3]) for l in rows)), '日志 t_full')

# ================================================================ 三、求解器核查
tot = bad = slow = 0; wr = 1.
for s in SE:
    for x in CK[s]['rec']:
        slow += x['s_milp'] > 1
        if x['opt'] > 0: tot += 1; bad += x['ub'] < x['opt'] * (1 - 1e-7); wr = min(wr, x['val'] / x['opt'])
chk('关预处理的错例', X, '48 14799 0.851', [bad, tot, '%.3f' % wr], src='原始 milpchk'); cond('有的时隙超过 1 秒', X, slow > 0, '%d 个时隙' % slow, '原始 milpchk')
b3 = log('b3rep.out'); kn = float(re.search(r'已知可行解 目标 (-[\d.]+)', b3)[1]); ob = {v: float(re.search(r'scipy %s .*?\n.*?\n默认 状态 0 目标 (-[\d.]+)' % re.escape(v), b3)[1]) for v in ('1.15.3', '1.16.3', '1.17.1', '1.18.1')}
chk('最小例：已知可行解好多少（%）', X, '4.7 4.7', [f(100 * (kn / ob[v] - 1), 1) for v in ('1.17.1', '1.18.1')], '最大违反 8.0e-10' in b3 and all(ob[v] < kn for v in ('1.15.3', '1.16.3')), '日志 b3rep')
vr = dict(re.findall(r'scipy (\S+) HiGHS (\S+)', log('highs_versions.out'))); chk('SciPy 所含 HiGHS 版本', X, '1.12.0 1.12.0', [vr['1.17.1'], vr['1.18.1']], src='日志 highs_versions')
E = {}; v = None
for l in log('b5all.out').split('\n'):
    q = re.match(r'== (\S+)', l); v = q[1] if q else v; q = re.match(r'\s+(\S+) (0\.\d+) (\S+) n (\d+) 错 (\d+)', l)
    if q: E[v, q[1], q[2], q[3]] = (int(q[4]), int(q[5]))
e12 = [E['1.12.0', '让开', e, p] for e in ('0.01', '0.001') for p in ('默认', '关预处理')]; b6 = log('b6.out')
cond('首段点让开后 1.12.0 不再出错', X, e12 == [(300, 0)] * 4 and all(re.search(r'%s 让开/%s n %d 上界错 0 低于β 0' % (a, p, n), b6) for a, n in (('48错例', 48), ('抽样', 300)) for p in ('默认', '关预处理')), e12, '日志 b5all、b6')
cond('关预处理不够；1.16.1 仍有错', X, E['1.12.0', '原', '0.001', '关预处理'][1] > 0 and E['1.16.1', '让开', '0.01', '默认'][1] > 0, (E['1.12.0', '原', '0.001', '关预处理'], E['1.16.1', '让开', '0.01', '默认']), '日志 b5all')
eq = {p: [E['1.12.0', '等式', e, p] for e in ('0.01', '0.001')] for p in ('默认', '关预处理')}
chk('等式写法：默认错、关预处理总数与错', X, '0 600 3', [sum(x[1] for x in eq['默认']), sum(x[0] for x in eq['关预处理']), sum(x[1] for x in eq['关预处理'])], src='日志 b5all')
b6n = [re.search(p, b6) for p in (r'48错例 原写法/默认 n (48) 上界错 (\d+) ', r'抽样 原写法/默认 n (300) 上界错 (\d+) .* ([\d.]+)', r'抽样 原写法/关预处理 n (300) 上界错 (\d+) ')]
chk('默认设置（开预处理）的错例', X, '48 5 300 7 0.900 300 0', [*b6n[0].groups(), *b6n[1].groups()[:2], f(float(b6n[1][3]), 3), *b6n[2].groups()], src='日志 b6')
ln = re.findall(r'线性: \|milp−贪心\|/ 最大 ([\d.e-]+) \|真最优−贪心\| 最大 ([\d.e-]+);无切换 milp 对真值最大差 ([\d.e-]+)', log('b4_hull.out'))
cond('线性部分不受影响（<6e-16）', X, len(ln) == 8 and max(float(v) for q in ln for v in q) < 6e-16, max(float(v) for q in ln for v in q), '日志 b4_hull')
cond('包络上界没有低于真最优、两个版本比值相同', X, all(h[6] == 0 for h in hull.values()) and all(hull[s, V12][:6] == hull[s, V16][:6] for s in SE), '两个版本', '日志 b4_hull')
rd = lambda *p: {(d['seed'], d['rho_net']): d for d in map(json.loads, open(os.path.join(ROOT, 'results', *p)))}
Q, M = rd('main', 'R25.jsonl'), rd('small_instances_rerun', 'R25_methods.jsonl'); g1, g2, p1_, p2_, inc, crit, opt0 = [], [], [], [], 0, 0, []
for k in Q:
    a = Q[k]['res']; UB, LBm, LP, Jm = a['exact:milp']['J_settle'], a['exact:milp']['bound'], a['exact:lp']['obj'], M[k]['J']; LB = max(LBm, LP)
    inc += LP > UB + 1e-9 or LBm < LP - 1e-9 or LBm > UB + 1e-9 or min(Jm.values()) < LB - 1e-9 or a['exact:milp']['settle_diff'] > 1e-6
    if a['exact:milp']['status'] == 0: opt0.append(UB)
    if UB > 0: g1.append(100 * (UB - LB) / UB); g2.append(100 * (UB - LP) / UB)
    p1_.append(Jm['pdws'] - LB); p2_.append(Jm['pdws'] - LP); crit += sum(v - LP <= .01 for v in Jm.values())
chk('20 例的间隙（%，界由求解器自报）', X + '、' + S7, '20 0.021 0.74', [len(Q), '%.3f' % min(g1), '%.2f' % max(g1)], inc == 0, '原始 R25')
chk('20 例只用 LP 下界：间隙（%）、J−LB 范围与中位、达标个数', X, '0.029 2.02 0.026 0.061 0.039 0', ['%.3f' % min(g2), '%.2f' % max(g2), '%.3f' % min(p2_), '%.3f' % max(p2_), '%.3f' % np.median(p2_), crit], src='原始 R25')
cond('证到最优的 2 例 J=0', X, opt0 == [0, 0], opt0, '原始 R25')
L = [json.loads(l) for l in open(os.path.join(ROOT, 'results', 'main', 'C1_LP.jsonl'))]
cond('储能扫描只有线性规划、状态正常', X, not any('exact:milp' in d['res'] for d in L) and all(v['status'] == 0 for d in L for v in d['res'].values()), sum(len(d['res']) for d in L), '原始 C1_LP')
pre = open(os.path.join(ROOT, 'preregistration', 'S6_预注册_v3.md'), encoding='utf-8').read(); cond('正式运行登记的 SciPy 版本是 1.17.1', X, 'scipy 1.17.1' in pre, '', '预注册')
pc = open(os.path.join(ROOT, 'code', 'sim_v2', 'policies.py'), encoding='utf-8').read(); cond('对照方法内部只有线性规划', X, pc.count('linprog(') >= 3 and 'milp(' not in pc, pc.count('linprog('), 'policies.py')
cond('积压变体的两个预注册身份', 'sec6_setup.tex', '消融对照' in pre and '“核心 5 法” = pdws、dws0、greedy、soc02、fluid_rs' in pre, '', '预注册')
bad = [i for i in R.items if not i['ok']]
R.dump(os.path.join(HERE, 'a14_out.json')); print('S19 核对 %d 项，%d 项不符' % (len(R.items), len(bad)))
