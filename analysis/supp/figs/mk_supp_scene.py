"""Supplement: layout of the two example deployments (N = 9, scale 1, and N = 16, scale 2), drawn with the same logic
as ../../figs/mk_fig_scene.py: ceiling transmitter grid, conveyor loop, workstations, shutdown-zone strips, and the
reachable footprint of one transmitter (45 deg scan limit). Geometry is read from a local read-only copy of the
frozen simulator; no instance is generated and no seed is used."""
import os
import sys
import math
sys.dont_write_bytecode = True
import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["svg.hashsalt"] = "0"
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.abspath(os.path.join(HERE, "..", "..", "..", "code", "sim_v2"))
sys.path.insert(0, SIM)
import _paths  # noqa: F401,E402
import instance  # noqa: E402
import sim  # noqa: E402

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.7))
info = {}
for ax, (N, sc) in zip(axes, [(9, 1), (16, 2)]):
    instance.setup(sc)
    tx = sim.tx_layout(N)
    s = np.linspace(0, sim.LOOP_LEN, 3000)
    xy = sim.arc_to_xy(s)
    st = sim.arc_to_xy(np.asarray(sim.STATION_ARCS))
    r45 = (sim.H_TX - sim.H_RX) * math.tan(math.radians(45))
    nz = 0
    for i, x0 in enumerate(np.arange(0, sim.FIELD, sim.ZONE_W)):
        ax.axvspan(x0, min(x0 + sim.ZONE_W, sim.FIELD), color="0.93" if i % 2 == 0 else "0.86", lw=0)
        ax.text(x0 + min(sim.ZONE_W, sim.FIELD - x0) / 2, sim.FIELD * 0.965, "zone %d" % (i + 1), ha="center", fontsize=6,
                color="0.35")
        nz += 1
    ax.plot(xy[:, 0], xy[:, 1], "-", color="#555555", lw=1.2, label="conveyor loop")
    ax.plot(st[:, 0], st[:, 1], "s", color="#a33ea1", ms=4, label="workstation")
    ax.plot(tx[:, 0], tx[:, 1], "^", color="#1f4e9c", ms=6, label="transmitter (ceiling)")
    k = N // 2
    ax.add_patch(plt.Circle(tx[k], r45, fill=False, ls="--", lw=0.8, color="#1f4e9c",
                            label=r"reach of one transmitter ($45^\circ$)"))
    ax.set_xlim(0, sim.FIELD); ax.set_ylim(0, sim.FIELD); ax.set_aspect("equal")
    ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("y (m)", fontsize=7); ax.tick_params(labelsize=6.5)
    ax.set_title("(%s) $N=%d$, %.0f m $\\times$ %.0f m floor" % ("a" if N == 9 else "b", N, sim.FIELD, sim.FIELD), fontsize=8)
    info[N] = dict(field=sim.FIELD, loop=float(sim.LOOP_LEN), stations=len(st), zones=nz, r45=r45)
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(os.path.join(HERE, "fig_scene.pdf"), metadata={"CreationDate": None, "ModDate": None})
print(info)
