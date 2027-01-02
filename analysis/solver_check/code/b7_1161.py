"""B1:1.16.1 默认设置下的错例再核:状态、界、各选项。用法 VENV/python b7_1161.py b5.pkl"""
import sys,pickle,numpy as np,highspy
from scipy.sparse import csc_matrix
src=open(sys.argv[0].replace("b7_1161","b2_settings")).read(); exec("def run"+src.split("def run")[1].split("def xfix")[0])
print(highspy.Highs().version())
for m in pickle.load(open(sys.argv[1],"rb")):
    if (m["i"],m["w"],m["eps"]) not in ((115,"原",.01),(115,"让开",.01),(159,"让开",.01),(155,"等式",.01),(155,"等式",.001)): continue
    ref=run(m,{"presolve":"off","mip_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9},fix=m["fix"]); print(m["i"],m["w"],m["eps"],"参照",ref)
    for k,o in {"默认":{},"关预处理":{"presolve":"off"},"关启发式":{"mip_heuristic_effort":0.},"关重启":{"mip_allow_restart":False},"关对称":{"mip_detect_symmetry":False},"容差1e-9":{"mip_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9}, "间隙1e-4":{"mip_rel_gap":1e-4}}.items():
        r=run(m,dict({"mip_rel_gap":1e-6},**o)); print("   ",k,round(r[0]/ref[0],4),round(r[1]/ref[0],4),r[2])
