"""独立核数：公共读取与判定工具（只读原始 jsonl / 冻结检验汇总，不调用 figs/ 下任何脚本）。"""
import json, os, collections
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RAW = os.path.join(ROOT, 'results', 'main')
UNB = os.path.join(ROOT, 'results', 'main_summary')

def orig_sha(path):
    """公开副本只替换了机器名等字段。文件与 FILE_MAP.csv 登记的公开校验码相符时,返回登记的原件 SHA-256;否则返回 None。"""
    import csv, hashlib
    rel = os.path.relpath(path, ROOT).replace(os.sep, '/')
    for r in csv.DictReader(open(os.path.join(ROOT, 'FILE_MAP.csv'), encoding='utf-8')):
        if r['public_file'] == rel:
            return r['original_sha256'] if hashlib.sha256(open(path, 'rb').read()).hexdigest() == r['public_sha256'] else None

_cache = {}
def load(name):
    """name 为 results/main 下文件名（不带 .jsonl），或绝对/相对 ROOT 的路径。"""
    if name in _cache:
        return _cache[name]
    p = name if name.endswith('.jsonl') else os.path.join(RAW, name + '.jsonl')
    if not os.path.isabs(p):
        p = os.path.join(ROOT, p) if not os.path.exists(p) else p
    rows = [json.loads(l) for l in open(p)]
    _cache[name] = rows
    return rows

def tests():
    return json.load(open(os.path.join(UNB, 'test_summary.json')))

def tests_by_id():
    return {(t['family'], t['id']): t for t in tests()}

def desc():
    return json.load(open(os.path.join(UNB, 'descriptive_summary.json')))

def cellkey(N, rho):
    r = ('%g' % rho)
    return f'N{N}ρ{r}'

def paired(rows, m_o, m_p='pdws', filt=None):
    """返回按 (N,rho,seed) 对齐的 (J_o, J_P) 数组。"""
    a, b = [], []
    for r in rows:
        if filt and not filt(r):
            continue
        J = r['J']
        if m_o in J and m_p in J:
            a.append(J[m_o]); b.append(J[m_p])
    return np.array(a), np.array(b)

def d_r(Jo, Jp):
    """mean d = mean(Jo-Jp)；r = 1 - sum Jp / sum Jo。"""
    return float(np.mean(Jo - Jp)), float(1 - Jp.sum() / Jo.sum())

def seed_pool(rows, m_o, m_p='pdws', filt=None, key=lambda r: r['seed']):
    """种子级合并：每个种子把若干格的 J 取平均（与预注册"种子为单元，合并八格"一致）。"""
    so = collections.defaultdict(list); sp = collections.defaultdict(list)
    for r in rows:
        if filt and not filt(r):
            continue
        J = r['J']
        if m_o in J and m_p in J:
            so[key(r)].append(J[m_o]); sp[key(r)].append(J[m_p])
    ks = sorted(so)
    return np.array([np.mean(so[k]) for k in ks]), np.array([np.mean(sp[k]) for k in ks]), ks

def wtl(Jo, Jp, tol=0.0):
    d = Jo - Jp
    return int((d > tol).sum()), int((np.abs(d) <= tol).sum()), int((d < -tol).sum())

class Rec:
    """记录每一条核对项。"""
    def __init__(self):
        self.items = []
    def add(self, sec, what, loc, paper, value, source, ok=None, note=''):
        if ok is None:
            ok = (str(paper) == str(value))
        self.items.append(dict(sec=sec, what=what, loc=loc, paper=str(paper), value=str(value),
                               ok=bool(ok), source=source, note=note))
        flag = '一致' if ok else '**不一致**'
        print(f'[{sec}] {what} | {loc} | 正文 {paper} | 重算 {value} | {flag} | {source} {note}')
    def dump(self, path):
        json.dump(self.items, open(path, 'w'), ensure_ascii=False, indent=1)

def f(x, nd):
    """按正文小数位四舍五入成字符串（处理 -0）。"""
    s = f'{x:.{nd}f}'
    if s.startswith('-') and float(s) == 0:
        s = s[1:]
    return s

def pct(x, nd=1):
    return f(100 * x, nd)
