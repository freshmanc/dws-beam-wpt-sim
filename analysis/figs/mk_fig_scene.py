"""Fig. 1: layout of the larger example deployment (N = 16, scale 2): ceiling transmitter grid, conveyor loop,
workstations, shutdown-zone strips, and the reachable footprint of one transmitter (45 deg scan limit).
Geometry is read from the frozen simulator (sim_v2_src: instance.setup and frozen/sim.py); no instance is
generated and no seed is used. The simulator code is imported read-only."""
import os
import sys
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.abspath(os.path.join(HERE, "..", "..", "code", "sim_v2"))
sys.path.insert(0, SIM)
import _paths  # noqa: F401,E402
import instance  # noqa: E402
import sim  # noqa: E402

instance.setup(2)
tx = sim.tx_layout(16)
s = np.linspace(0, sim.LOOP_LEN, 3000)
xy = sim.arc_to_xy(s)
st = sim.arc_to_xy(np.asarray(sim.STATION_ARCS))
r45 = (sim.H_TX - sim.H_RX) * math.tan(math.radians(45))

fig, ax = plt.subplots(figsize=(3.6, 3.4))
for i, x0 in enumerate(np.arange(0, sim.FIELD, sim.ZONE_W)):
    ax.axvspan(x0, min(x0 + sim.ZONE_W, sim.FIELD), color="0.93" if i % 2 == 0 else "0.86", lw=0)
    ax.text(x0 + sim.ZONE_W / 2, sim.FIELD - 0.5, "zone %d" % (i + 1), ha="center", fontsize=6, color="0.35")
ax.plot(xy[:, 0], xy[:, 1], "-", color="#555555", lw=1.2, label="conveyor loop")
ax.plot(st[:, 0], st[:, 1], "s", color="#a33ea1", ms=4, label="workstation")
ax.plot(tx[:, 0], tx[:, 1], "^", color="#1f4e9c", ms=6, label="transmitter (ceiling)")
k = 5
ax.add_patch(plt.Circle(tx[k], r45, fill=False, ls="--", lw=0.8, color="#1f4e9c"))
ax.set_xlim(0, sim.FIELD); ax.set_ylim(0, sim.FIELD); ax.set_aspect("equal")
ax.set_xlabel("x (m)", fontsize=7); ax.set_ylabel("y (m)", fontsize=7); ax.tick_params(labelsize=6.5)
ax.legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=3, frameon=False)
fig.savefig(os.path.join(HERE, "fig_scene.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "fig_scene.png"), dpi=150, bbox_inches="tight")
print("field", sim.FIELD, "loop", sim.LOOP_LEN, "stations", len(st), "r45", r45)
