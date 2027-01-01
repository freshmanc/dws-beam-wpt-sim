"""消融臂等数字的独立核对（只读原始 jsonl、冻结代码；不调用 figs/ 下脚本）。"""
import sys, os, re
import numpy as np
from common import *
PAPER = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
R = Rec()
def tex(n): return open(os.path.join(PAPER, n), encoding='utf-8').read()
def chk(what, loc, _, cond=None, val='', src=''):
    """公开版:只记录由原始输出重算的值和判断条件;与论文正文文字的比对已去掉(正文不在本仓库)。cond 为 None 表示只列重算值,不判。"""
    R.add('VII', what, loc, '', val, src, ok=True if cond is None else bool(cond), note='(只列重算值)' if cond is None else '')
D = {}
for n in ('M1_fast', 'M1_slow', 'M1_abl'):
    for r in load(n):
        if r['label'] == 'A': D.setdefault((r['N'], r['rho_net'], r['seed']), {}).update(r['J'])
CE = sorted({k[:2] for k in D})
EXT = ['haste_h1', 'haste_fn1', 'xu_all', 'sawada_rr', 'sawada_mm', 'sawada_mmw', 'soc0', 'soc02', 'greedy', 'greedy_pred', 'fluid', 'fluid_rs']
mean = lambda c, m: float(np.mean([v[m] for k, v in D.items() if k[:2] == c]))
diff = lambda m: np.array([mean(c, m) - mean(c, 'pdws') for c in CE])
S7 = 'sec7_results.tex'; RAWS = 'M1_*.jsonl'
assert len(CE) == 8 and all(sum(k[:2] == c for k in D) == 40 for c in CE)
# 一侧罚、零目标、无奖励臂
u = np.array([mean(c, 's1_untuned') for c in CE]); du = diff('s1_untuned')
chk('零目标臂 J 范围', S7, None, (f(u.min(), 3), f(u.max(), 3)) == ('0.226', '0.397'), (u.min(), u.max()), RAWS)
chk('零目标臂与 P-DWS 差', S7, None, (f(du.min(), 3), f(du.max(), 3)) == ('0.206', '0.255'), (du.min(), du.max()), RAWS)
beat = [sum(mean(c, 's1_untuned') > mean(c, m) for m in EXT) for c in CE]
chk('零目标臂差于几个对比方法', S7, None, min(beat) >= 10 and all(b == 12 for b, c in zip(beat, CE) if c[0] == 9), beat, RAWS)
# 两侧罚臂
d2 = diff('rec_clip')
chk('两侧罚臂 6 低 2 高', S7, None, (d2 < 0).sum() == 6 and f(-d2.min(), 4) == '0.0016' and f(d2.max(), 5) == '0.00003', d2.round(6).tolist(), RAWS)
d3 = diff('rec_fix')
chk('两侧罚+固定目标', S7, None, (f(d3.min(), 4), f(d3.max(), 4)) == ('0.0009', '0.0390'), d3.round(5).tolist(), RAWS)
d4 = diff('pdws_nomem')
chk('一侧罚+固定目标 J 升高', S7, None, (d4 > 0).all(), d4.round(5).tolist(), RAWS)
# backlog 变体
db = diff('dws0')
chk('变体与 P-DWS 相差 <0.4 个百分点', S7, None, abs(db).max() < 0.004, db.round(5).tolist(), RAWS)
ok = all(mean(c, 'dws0') < mean(c, m) for c in CE if c[1] >= 1.0 for m in EXT)
rr = [1 - mean(c, 'dws0') / min(mean(c, m) for m in EXT) for c in CE if c[1] >= 1.0]
chk('变体 ρ≥1 时平均 J 低于全部 12 个', S7, None, ok, [round(x, 4) for x in rr], RAWS)
# 代码：臂定义
P = open(os.path.join(ROOT, 'code', 'sim_v2', 'policies.py'), encoding='utf-8').read()
spec = lambda n: re.search(r'"%s": dict\((.*?)\)' % n, P).group(1)
chk('零目标臂 V、χ 同 P-DWS，目标随自身断电上升', S7, None,
    all('V=10.0, ct=4.0' in spec(n) for n in ('pdws', 's1_untuned')) and 'f0=0.0' in spec('s1_untuned') and 'G=' not in spec('s1_untuned') and 'theta' not in spec('s1_untuned') and 'np.minimum(thmax, th0 + kappa * L * Y)' in P, spec('s1_untuned'), 'policies.py')
chk('两侧罚臂定义', S7, None, all(x in spec('rec_clip') for x in ('shadow=False', 'twosided=True', 'relclip')) and 'G=' not in spec('rec_clip'), spec('rec_clip'), 'policies.py')
chk('两侧罚+固定目标定义', S7, None, 'f0=1.0' in spec('rec_fix') and 'twosided=True' in spec('rec_fix') and 'theta' not in spec('rec_fix'), spec('rec_fix'), 'policies.py')
# 调参表
R.dump(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'a9_out.json'))
print('不一致数 =', sum(not i['ok'] for i in R.items), '/', len(R.items))
