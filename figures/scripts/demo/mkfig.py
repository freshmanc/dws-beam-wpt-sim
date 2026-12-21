import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
import sim
sim.set_phys(2.0, 45.0); sim.set_line(0.2); sim.set_scale(1, station_density=True, station_mult=2)
EN = os.environ.get("FIG_LANG", "zh") == "en"
OUTDIR = os.environ.get("FIG_OUT") or (os.path.join(ROOT, "figures", "output") if EN else os.path.join(HERE, ".."))
os.makedirs(OUTDIR, exist_ok=True)
T = lambda zh, en: en if EN else zh
_CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if not EN:
    font_manager.fontManager.addfont(_CJK)
plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"] if EN else [font_manager.FontProperties(fname=_CJK).get_name(), "DejaVu Sans"]
plt.rcParams["font.size"] = 8; plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
z = np.load(os.path.join(HERE, "trace.npz"))

PS = json.load(open(os.path.join(HERE, "persons_snap.json")))
C_PER = "#2f855a"
def _icon_parts(x, y, h):
    r = 0.12 * h
    head = (x, y + 0.5 * h - r)
    neck, hip = (x, y + 0.5 * h - 2.35 * r), (x, y - 0.1 * h)
    sh = (x, y + 0.18 * h)
    segs = [[neck, hip],
            [(x - 0.27 * h, y - 0.04 * h), sh, (x + 0.27 * h, y - 0.04 * h)],
            [(x - 0.19 * h, y - 0.5 * h), hip, (x + 0.19 * h, y - 0.5 * h)]]
    return head, r, segs
def person_icon(ax, x, y, h, zorder=8, lw=1.8):
    from matplotlib.patches import Circle
    head, r, segs = _icon_parts(x, y, h)
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=lw + 1.4, foreground="white")]
    for sg in segs:
        sg = np.array(sg); ax.plot(sg[:, 0], sg[:, 1], color=C_PER, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=zorder, clip_on=False, path_effects=halo)
    ax.add_patch(Circle(head, r, facecolor=C_PER, edgecolor=C_PER, lw=0.8, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")], zorder=zorder + 0.1, clip_on=False))
class PersonHandle:
    def __init__(self, label): self._l = label
    def get_label(self): return self._l
class PersonHandler:
    def legend_artist(self, legend, orig, fontsize, hb):
        from matplotlib.patches import Circle
        from matplotlib.lines import Line2D
        h = hb.height * 1.9; x = hb.xdescent + hb.width / 2; y = hb.ydescent + hb.height / 2
        head, r, segs = _icon_parts(x, y, h)
        arts = [Circle(head, r, facecolor=C_PER, edgecolor=C_PER, lw=0.8, transform=hb.get_transform())]
        for sg in segs:
            sg = np.array(sg); arts.append(Line2D(sg[:, 0], sg[:, 1], color=C_PER, lw=1.8, solid_capstyle="round", transform=hb.get_transform()))
        for a in arts: hb.add_artist(a)
off = z["avail"].sum(0) < z["avail"].shape[0]
eps, t = [], 0
while t < len(off):
    if off[t]:
        s = t
        while t < len(off) and off[t]: t += 1
        eps.append((s, t))
    t += 1
s, e = next(x for x in eps if x[0] >= 300 and x[1] - x[0] >= 60)
w0, w1 = s - 60, e + 240
snaps = [s - 10, (s + e) // 2, e + 10]
F = sim.FIELD; loop = sim.LOOP; tx = z["tx"]; pos = z["pos"]
LOW = 0.2

fig = plt.figure(figsize=(7.16, 2.0))
gs = fig.add_gridspec(1, 6, left=0.01, right=0.995, top=0.82, bottom=0.17, wspace=0.08)
titles = T(["(a) 停机前 t={}~s", "(b) 停机中 t={}~s", "(c) 停机刚结束 t={}~s"], ["(a) Before shutdown, t={}~s", "(b) During shutdown, t={}~s", "(c) Just after shutdown, t={}~s"])
for i, tt in enumerate(snaps):
    for j, (m, lab) in enumerate((("dws", "DWS"), ("greedy", "Greedy"))):
        ax = fig.add_subplot(gs[0, 2 * i + j])
        ax.plot(loop[:, 0], loop[:, 1], color="#9a9a9a", lw=1.2, zorder=1)
        assert PS["snaps"][i] == tt
        for pxy in PS["persons"][str(tt)]:
            person_icon(ax, pxy[0], pxy[1], 1.7, zorder=9, lw=1.1)
        soc = z[f"{m}_soc"][tt]; p = pos[:, tt]
        low = soc < LOW
        ax.scatter(p[~low, 0], p[~low, 1], s=9, color="#e07b00", edgecolor="black", lw=0.2, zorder=4)
        ax.scatter(p[low, 0], p[low, 1], s=13, color="white", edgecolor="#b00020", lw=0.9, zorder=4)
        av = z["avail"][:, tt].astype(bool); row = z[f"{m}_row"][tt]
        ax.scatter(tx[av, 0], tx[av, 1], marker="^", s=18, color="#c53030", edgecolor="black", lw=0.3, zorder=5)
        ax.scatter(tx[~av, 0], tx[~av, 1], marker="^", s=18, color="white", edgecolor="#777777", lw=0.6, zorder=5)
        tg = sorted({int(k) for k in row if k >= 0})
        if tg: ax.scatter(p[tg, 0], p[tg, 1], s=34, facecolor="none", edgecolor="#1a1a1a", lw=0.7, zorder=4.5)
        for n in range(len(row)):
            if row[n] >= 0:
                ax.plot([tx[n, 0], p[row[n], 0]], [tx[n, 1], p[row[n], 1]], color="#c53030", lw=0.6, zorder=3)
        ax.set_xlim(-0.3, F + 0.3); ax.set_ylim(-0.3, F + 0.3); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lab, fontsize=7.5, pad=1.5)
        if j == 0:
            ax.text(1.04, 1.2, titles[i].format(tt).replace("~", " "), transform=ax.transAxes, ha="center", fontsize=8)
h = [plt.Line2D([], [], marker="^", ls="", color="#c53030", markeredgecolor="black", markeredgewidth=0.3, ms=4.5, label=T("发射器在发", "Transmitting")),
     plt.Line2D([], [], marker="^", ls="", markerfacecolor="white", markeredgecolor="#777777", ms=4.5, label=T("发射器停机", "Shut down")),
     plt.Line2D([], [], color="#c53030", lw=0.8, label=T("对准连线", "Beam assignment")),
     plt.Line2D([], [], marker="o", ls="", color="#e07b00", markeredgecolor="black", markeredgewidth=0.2, ms=3.5, label=T("托盘内嵌节点", "Pallet-embedded node")),
     plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#b00020", ms=4, label=T(f"电量低于满电 {int(LOW*100)}%", f"Charge below {int(LOW*100)}% of full")),
     plt.Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="#1a1a1a", markeredgewidth=0.7, ms=5.5, label=T("被对准的节点", "Targeted node")),
     PersonHandle(label=T("人员", "Worker"))]
fig.legend(handles=h, loc="lower center", ncol=7, handler_map={PersonHandle: PersonHandler()}, fontsize=T(7, 6.5), frameon=False, bbox_to_anchor=(0.5, -0.01), handletextpad=T(0.3, 0.25), columnspacing=T(0.8, 0.6))
fig.savefig(os.path.join(OUTDIR, "fig_outage.pdf")); fig.savefig(os.path.join(OUTDIR, "fig_outage.png"), dpi=220)
fig = plt.figure(figsize=(3.5, 1.95))
gb = fig.add_gridspec(1, 2, left=0.13, right=0.985, top=0.74, bottom=0.2, wspace=0.42)
ax1 = fig.add_subplot(gb[0, 0]); ax2 = fig.add_subplot(gb[0, 1])
tt = np.arange(w0, w1)
for m, lab, c, ls in (("dws", "DWS", "#1f5fa8", "-"), ("greedy", "Greedy", "#555555", "--")):
    ax1.plot(tt, z[f"{m}_soc"][w0:w1].mean(1), color=c, ls=ls, lw=1.1, label=lab)
    ax2.plot(tt, np.cumsum(z[f"{m}_short"][w0:w1].sum(1)), color=c, ls=ls, lw=1.1, label=lab)
for ax in (ax1, ax2):
    ax.axvspan(s, e, color="#f2c94c", alpha=0.25, lw=0)
    for x in snaps: ax.axvline(x, color="#999999", lw=0.5, ls=":")
    ax.set_xlim(w0, w1); ax.set_xlabel(T("时间 t (s)", "Time t (s)"), labelpad=1, fontsize=7); ax.tick_params(labelsize=6)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax1.set_ylabel(T("平均电量 / 满电", "Average charge (fraction of full)"), labelpad=1, fontsize=7); ax1.set_title(T("(a) 20 个节点的平均电量", "(a) Average charge of 20 nodes"), fontsize=7.5, pad=2)
ax2.set_ylabel(T("累计缺电 (节点·秒)", "Cumulative outage (node·s)"), labelpad=1, fontsize=7); ax2.set_title(T("(b) 累计缺电", "(b) Cumulative outage"), fontsize=7.5, pad=2)
hc = [plt.Line2D([], [], color="#1f5fa8", lw=1.1, label="DWS"), plt.Line2D([], [], color="#555555", ls="--", lw=1.1, label="Greedy"),
      plt.Rectangle((0, 0), 1, 1, color="#f2c94c", alpha=0.35, label=T("停机时段", "Shutdown period")), plt.Line2D([], [], color="#999999", lw=0.6, ls=":", label=T("快照时刻", "Snapshot time"))]
fig.legend(handles=hc, loc="upper center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.55, 1.0), handletextpad=0.3, columnspacing=0.8, handlelength=1.6)
fig.savefig(os.path.join(OUTDIR, "fig_outage_curve.pdf")); fig.savefig(os.path.join(OUTDIR, "fig_outage_curve.png"), dpi=220)
import json as _j
ROWS = [_j.loads(l) for l in open(os.path.join(ROOT, "v4_main_cheap.jsonl"))]
gap = sorted(r["J"]["greedy"] - r["J"]["lyap0"] for r in ROWS if r["N"] == 9 and r["rho_net"] == 1.1)
meta = json.load(open(os.path.join(HERE, "trace_meta.json")))
num = dict(episode=[int(s), int(e)], window=[int(w0), int(w1)], snaps=[int(x) for x in snaps], low=LOW)
for m in ("dws", "greedy"):
    soc, sh = z[f"{m}_soc"], z[f"{m}_short"]
    dead_t = [int(np.argmax(sh[s:e, k] > 0)) + s for k in range(sh.shape[1]) if (sh[s:e, k] > 0).any()]
    num[m] = dict(n_low_snaps=[int((soc[x] < LOW).sum()) for x in snaps],
                  soc_start_range=[float(soc[s - 1].min()), float(soc[s - 1].max())], soc_mean_start=float(soc[s - 1].mean()), soc_mean_end=float(soc[e - 1].mean()),
                  soc_mean_w1=float(soc[w1 - 1].mean()), short_during=float(sh[s:e].sum()), short_after=float(sh[e:w1].sum()),
                  short_window=float(sh[w0:w1].sum()), n_dead_during=len(dead_t), first_dead=(min(dead_t) if dead_t else None),
                  first_dead_any=int(min(np.argmax(sh[w0:w1, k] > 0) + w0 for k in range(sh.shape[1]) if (sh[w0:w1, k] > 0).any())),
                  J=meta["J"][m])
gi = meta["J"]["greedy"] - meta["J"]["dws"]
num["gap_this"] = gi; num["gap_cell_median"] = float(np.median(gap)); num["gap_cell_n_smaller"] = int(sum(g < gi for g in gap)); num["gap_cell_n"] = len(gap)
json.dump(num, open(os.path.join(OUTDIR, "fig_outage_numbers.json") if EN else os.path.join(HERE, "fig_numbers.json"), "w"), indent=1)
print(json.dumps(num, indent=1))
