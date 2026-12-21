import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "supp3_1019"))
import run_supp3 as S
from common import drive

if __name__ == "__main__":
    k3 = lambda d: (d["N"], d["seed"], d["rho_net"]) if isinstance(d, dict) else tuple(d[:3])
    drive(os.path.join(HERE, "lp2.jsonl"), [(9, 80_000 + s, rho) for rho in (0.9, 1.1) for s in range(10)], S.job_lp, k3, int(sys.argv[1]))
