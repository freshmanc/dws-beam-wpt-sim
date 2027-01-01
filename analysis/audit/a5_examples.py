"""例 2 仿真小数（独立调用 constructed_examples/toy.py 的模拟器 run；不调用 figs 脚本）。"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'constructed_examples'))
from toy import run
K = 3; ev = 3.3
def mk(D):
    def Ef(t):
        E = np.diag([ev] * K)
        if t < D: E = E.copy(); E[0, 0] = 0.0
        return E
    return Ef
for D in [3000, 30000]:
    _, _, o0 = run(mk(D), D + 6000, K, 0.5, "dws0", b0=[0.6] * K)
    _, _, op = run(mk(D), D + 6000, K, 0.5, "pdws", b0=[0.6] * K, em=np.full(K, ev))
    print(f'D={D}: 恢复后 6000 s 节点1+2 断电  backlog={o0[D:,1:].sum():.2f}  P-DWS={op[D:,1:].sum():.2f}  中断期 P-DWS={op[:D,1:].sum():.2f}')
