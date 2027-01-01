import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import json, sys, time
import run_v4_main as R

if __name__ == "__main__":
    import baselines2 as B, sim
    with open(sys.argv[1], "a") as f:
        for N, K, sc in R.CASES:
            for s in range(10):
                inst, _ = R.make(N, K, sc, 80_000 + s, 1.0)
                t0 = time.perf_counter(); B.lyapunov(inst, 0.0); w = time.perf_counter() - t0
                f.write(json.dumps(dict(N=N, seed=80_000 + s, rho_net=1.0, wall_s=w, per_decision_ms=1000 * w / inst.T,
                                        cpus=open("/proc/self/status").read().split("Cpus_allowed_list:")[1].split()[0])) + "\n"); f.flush()
