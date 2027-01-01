"""表 II 中“varied in”各档与原始 cfg 对照。"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(__file__))
from common import *
def vals(spec, key):
    return sorted(set(json.dumps(r['cfg'].get(key), sort_keys=True) for r in load(spec)))
print('M2s node', vals('M2s', 'node'))
print('M2s obs', vals('M2s', 'obs'))
print('R21 pos', vals('R21', 'pos_sigma')); print('R23 arr', vals('R23', 'arr')); print('R26 dt', vals('R26', 'dt'))
print('R22 eps', sorted(set((r['label'], r['cfg']['eps_sched'], str(r['cfg']['eps_settle'])) for r in load('R22'))))
print('R27 gerr', vals('R27', 'gerr_db')); print('R28 fade', vals('R28', 'fade'))
print('C1 autonomy', sorted(set(r['cfg']['autonomy_s'] for s in ['C1_c150','C1_c300','C1_c600','C1_c1200','C1_c2400'] for r in load(s))), 'b0_ref', sorted(set(str(r['cfg']['b0_ref_s']) for s in ['C1_c150','C1_c2400'] for r in load(s))))
print('L1 lam', vals('L1', 'lam'))
print('M1 cfg', load('M1_fast')[0]['cfg'])
print('M1L cfg rect', vals('M1L_fast', 'rect'))
print('R24 (N,K)', sorted(set((r['N'], r['K']) for r in load('R24'))))
print('R25 (N,K,T,Ts,rho)', sorted(set((r['N'], r['K'], r['T'], r['T_score'], r['rho_net']) for r in load('R25'))))
print('C1_LP (N,rho,seeds)', sorted(set((r['N'], r['rho_net']) for r in load('C1_LP'))), min(r['seed'] for r in load('C1_LP')), max(r['seed'] for r in load('C1_LP')))
print('test seeds main', min(r['seed'] for r in load('M1_fast')), max(r['seed'] for r in load('M1_fast')))
print('R25 milp tl', load('R25')[0]['exact'])
