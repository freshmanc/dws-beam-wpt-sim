"""把 sim_v2/frozen/(前期冻结代码的副本,只改过注释)放到 sys.path 最前面。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, "frozen")
for p in (FROZEN, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
