import os, sys, json, math
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
import run_v4_main as R, sim, beam

inst, _ = R.make(16, 40, 2, 80000, 1.0)
z = np.load(os.path.join(HERE, "trace.npz")); sel = json.load(open(os.path.join(HERE, "select.json")))
t, ns, ks = sel["tstar"], sel["nstar"], sel["kstar"]
assert np.array_equal(z["avail"], inst.avail[:, :R.T_SCORE] & inst.on[None, :R.T_SCORE])

EN = os.environ.get("FIG_LANG", "zh") == "en"
OUTDIR = os.environ.get("FIG_OUT") or (os.path.join(ROOT, "figures", "output") if EN else os.path.join(HERE, ".."))
os.makedirs(OUTDIR, exist_ok=True)
T = lambda zh, en: en if EN else zh
_CJK = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if not EN:
    font_manager.fontManager.addfont(_CJK)
plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"] if EN else [font_manager.FontProperties(fname=_CJK).get_name(), "DejaVu Sans"]
plt.rcParams["font.size"] = 8; plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42; plt.rcParams["ps.fonttype"] = 42
FS = 7.5
LOW = 0.2
C_ON, C_IDLE, C_OFF = "#c53030", "#f6c343", "#777777"

F = sim.FIELD; loop = sim.LOOP; tx = inst.tx; N, K = inst.N, inst.K
p = inst.pos[:, t]; soc = z["soc"][t]; row = z["row"][t]; av = z["avail"][:, t].astype(bool)
on = av & (row >= 0); idle = av & (row < 0); off = ~av
Ps = sim.spill_at(inst, t)

evs = sel["events"]; exy = sim.entrance_xy()
pp0 = inst.person_pos[t]
pp1 = sim.person_xy_at(evs[-1], min(float(t + 1), evs[-1]["t_out"]), exy)
zs = sorted({sim.zone_index(float(pp0[0])), sim.zone_index(float(pp1[0]))})
off_rule = np.zeros(N, dtype=bool)
for zi in zs: off_rule[inst.comp["zones"][zi]["off"]] = True
assert np.array_equal(off_rule, off), (zs, np.where(off)[0], np.where(off_rule)[0])
assert len(evs) == 1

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
        return arts[0]

fig = plt.figure(figsize=(7.16, 2.6))
axa = fig.add_axes([0.035, 0.115, 0.32, 0.77])
nz = int(math.ceil(F / sim.ZONE_W))
for i in range(nz):
    x0, x1 = i * sim.ZONE_W, min((i + 1) * sim.ZONE_W, F)
    hit = i in zs
    axa.add_patch(Rectangle((x0, 0), x1 - x0, F, facecolor=("#f2c94c" if hit else "none"), alpha=(0.28 if hit else 1),
                            edgecolor="none", zorder=0))
    if i > 0: axa.plot([x0, x0], [0, F], color="#9fb3c8", lw=0.5, ls="--", zorder=0)
    axa.text((x0 + x1) / 2, F + 0.3, T(f"区 {i + 1}", f"Zone {i + 1}"), ha="center", va="bottom", fontsize=7, color="#4a6178")
axa.add_patch(Rectangle((0, 0), F, F, fill=False, edgecolor="black", lw=0.7, zorder=1))
axa.plot(loop[:, 0], loop[:, 1], color="#9a9a9a", lw=1.6, solid_capstyle="round", zorder=2)
for a in (5.0, 26.0, 50.0, 75.0):
    q0 = sim.arc_to_xy(np.array([a]))[0]; q1 = sim.arc_to_xy(np.array([a + 1.2]))[0]
    axa.add_patch(FancyArrowPatch(q0, q1, arrowstyle="-|>", mutation_scale=6, color="#4d4d4d", lw=0.7, zorder=3))
st = np.array(sim.STATIONS)
axa.scatter(st[:, 0], st[:, 1], marker="s", s=30, facecolor="white", edgecolor="#2b6cb0", lw=0.9, zorder=3)
TX_DY = -1.0
txp = tx + np.array([0.0, TX_DY])
for n in np.where(on)[0]:
    axa.plot([txp[n, 0], p[row[n], 0]], [txp[n, 1], p[row[n], 1]], color=C_ON, lw=1.0, zorder=9, solid_capstyle="round")
tgt = np.array(sorted(set(int(k) for k in row[on])))
PAIRS = [(int(n) + 1, int(row[n])) for n in np.where(on)[0]]
low = soc < LOW
axa.scatter(p[~low, 0], p[~low, 1], s=8, color="#e07b00", edgecolor="black", lw=0.2, zorder=5)
axa.scatter(p[tgt, 0], p[tgt, 1], s=12, color="#e07b00", edgecolor=C_ON, lw=0.9, zorder=8)
axa.scatter(p[low, 0], p[low, 1], s=12, color="white", edgecolor="#b00020", lw=0.9, zorder=5)
axa.scatter(txp[on, 0], txp[on, 1], marker="^", s=15, color=C_ON, edgecolor="black", lw=0.35, zorder=6)
axa.scatter(txp[idle, 0], txp[idle, 1], marker="^", s=15, color=C_IDLE, edgecolor="black", lw=0.35, zorder=6)
axa.scatter(txp[off, 0], txp[off, 1], marker="^", s=15, color="white", edgecolor=C_OFF, lw=0.7, zorder=6)
axa.text(txp[ns, 0] + 0.35, txp[ns, 1] - 0.3, str(ns + 1), fontsize=7, color=C_ON, ha="left", va="top", zorder=8)
ev = evs[0]; dest = np.array([ev["sx"], ev["sy"]])
axa.plot([exy[0], dest[0]], [exy[1], dest[1]], ls=(0, (2, 1.5)), color="#2f855a", lw=0.9, zorder=4)
axa.scatter([dest[0]], [dest[1]], marker="x", s=14, color="#2f855a", lw=0.9, zorder=7)
person_icon(axa, pp0[0], pp0[1], 1.9, zorder=10)
axa.annotate(T("人员\n刚进入", "Worker\njust entered"), xy=(pp0[0] + 0.7, pp0[1] + 0.2), xytext=(4.45, 9.95), fontsize=FS, color="#2f855a", ha="left", va="center", linespacing=1.1, zorder=8,
             arrowprops=dict(arrowstyle="-", lw=0.5, color="#2f855a", shrinkA=1, shrinkB=2))
axa.text(T(8.35, 7.95), dest[1] - 0.7, T("目的地", "Destination"), fontsize=T(7, 6), color="#2f855a", ha="left", va="top", zorder=8)
seg_x = (p[ks, 0] - 3.0, p[ks, 0] + 3.0)
axa.plot(seg_x, [p[ks, 1] + 0.75] * 2, color="#1f5fa8", lw=0.8, zorder=7)
for xx in seg_x: axa.plot([xx, xx], [p[ks, 1] + 0.55, p[ks, 1] + 0.95], color="#1f5fa8", lw=0.8, zorder=7)
axa.text(13.95, p[ks, 1] + 1.0, T("(b) 剖面", "(b) Profile"), fontsize=7, color="#1f5fa8", ha="center", va="bottom", zorder=7)
axa.set_xlim(0, F); axa.set_ylim(0, F); axa.set_aspect("equal")
axa.set_xticks([0, 4, 8, 12, 16, 20]); axa.set_yticks([0, 4, 8, 12, 16, 20])
axa.tick_params(labelsize=7, length=2, pad=1)
axa.set_xlabel("x (m)", fontsize=7.5, labelpad=0); axa.set_ylabel("y (m)", fontsize=7.5, labelpad=0)
axa.set_title(T(f"(a) 俯视快照(N=16,t={t} s)", f"(a) Top-view snapshot (N=16, t={t} s)"), fontsize=8, pad=13)

assert idle.sum() == 0 and low.sum() == 0
assert idle.sum() == 0
h1 = [plt.Line2D([], [], marker="^", ls="", color=C_ON, markeredgecolor="black", markeredgewidth=0.35, ms=4.8, label=T(f"在发({int(on.sum())} 台)", f"Transmitting ({int(on.sum())})")),
     plt.Line2D([], [], marker="^", ls="", markerfacecolor="white", markeredgecolor=C_OFF, ms=4.8, label=T(f"停机({int(off.sum())} 台)", f"Shut down ({int(off.sum())})")),
     plt.Line2D([], [], color=C_ON, lw=0.9, marker="o", markevery=[1], markerfacecolor="#e07b00", markeredgecolor=C_ON, markeredgewidth=1.0, ms=4, label=T("对准的节点", "Targeted node"))]
h2 = [plt.Line2D([], [], marker="o", ls="", color="#e07b00", markeredgecolor="black", markeredgewidth=0.2, ms=3.5, label=T("托盘内嵌节点", "Pallet-embedded node")),
     plt.Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor="#2b6cb0", ms=4.5, label=T("工位", "Workstation")),
     plt.Line2D([], [], color="#9a9a9a", lw=1.6, label=T("闭合输送线", "Closed-loop conveyor")),
     PersonHandle(label=T("人员", "Worker")),
     plt.Line2D([], [], ls=(0, (2, 1.5)), color="#2f855a", lw=0.9, label=T("人员往返路径", "Worker path")),
     Rectangle((0, 0), 1, 1, color="#f2c94c", alpha=0.4, label=T("人员本秒所在区", "Occupied zone"))]
LK = dict(loc="upper left", ncol=1, fontsize=FS, frameon=False, handlelength=1.5, handletextpad=0.4, labelspacing=0.5, title_fontsize=FS, alignment="left")
fig.add_artist(fig.legend(handles=h1, bbox_to_anchor=(0.355, 0.90), title=T("发射器(天花板)", "Transmitters (ceiling)"), **LK))
fig.legend(handles=h2, bbox_to_anchor=(0.355, 0.585), title=T("场地与人员", "Floor and worker"), handler_map={PersonHandle: PersonHandler()}, **LK)

y0 = p[ks, 1]
seg_nodes = [j for j in range(K) if abs(p[j, 1] - y0) < 1e-9 and abs(p[j, 0] - p[ks, 0]) <= 3.0 + 1e-9]
assert all(abs(p[j, 1] - y0) < 1e-9 for j in seg_nodes)
xs = lambda x: x - p[ks, 0]
xg = np.linspace(p[ks, 0] - 3.3, p[ks, 0] + 3.3, 1321)
rxg = np.stack([xg, np.full_like(xg, y0)], axis=1)
u, d, cos_t = beam.directions(tx[ns:ns + 1], rxg)
uk, dk, _ = beam.directions(tx[ns:ns + 1], p[ks:ks + 1])
friis = sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * math.pi * d[0])) ** 2 * cos_t[0] ** sim.Q_SCAN * sim.ETA
sig = beam.pattern(u[0], uk[0, 0][None, :], inst.nel)
Pcurve = friis * sig
Pn = Ps[ns, ks]
for j in seg_nodes:
    uj, dj, cj = beam.directions(tx[ns:ns + 1], p[j:j + 1])
    sj = 1.0 if j == ks else float(beam.pattern(uj[0, 0], uk[0, 0], inst.nel))
    fj = sim.P_TX * sim.G_TX * sim.G_RX * (sim.LAM / (4 * math.pi * dj[0, 0])) ** 2 * cj[0, 0] ** sim.Q_SCAN * sim.ETA
    ref = fj * sj if (j == ks or sj >= inst.spill_eps) else 0.0
    assert abs(ref - Pn[j]) <= 1e-12 + 1e-9 * abs(ref), (j, ref, Pn[j])
half = xg[sig >= 0.5]; hp = (half.min(), half.max())
_i0 = int(np.argmax(sig)); _iL = _i0
while _iL > 0 and sig[_iL - 1] < sig[_iL]: _iL -= 1
_iR = _i0
while _iR < len(sig) - 1 and sig[_iR + 1] < sig[_iR]: _iR += 1
nulls = (xg[_iL], xg[_iR])
print("主瓣第一零点(相对目标, m):", round(nulls[0] - p[ks, 0], 3), round(nulls[1] - p[ks, 0], 3), file=sys.stderr)
_jL = _i0
while _jL > 0 and sig[_jL - 1] >= inst.spill_eps: _jL -= 1
_jR = _i0
while _jR < len(sig) - 1 and sig[_jR + 1] >= inst.spill_eps: _jR += 1
print("主瓣红段端点(σ=ε, 相对目标, m):", round(xg[_jL] - p[ks, 0], 3), round(xg[_jR] - p[ks, 0], 3), file=sys.stderr)
edges = (xg[_jL], xg[_jR])

axb = fig.add_axes([0.585, 0.445, 0.405, 0.445])
axp = fig.add_axes([0.585, 0.12, 0.405, 0.205], sharex=axb)
H = sim.H_TX; Hr = sim.H_RX; txx = xs(tx[ns, 0])
axb.axhline(H, color="#555555", lw=1.0); axb.text(3.3, H - 0.1, T("天花板", "Ceiling"), fontsize=7, va="top", ha="right")
axb.axhline(0, color="#555555", lw=1.0); axb.text(-2.7, 0.08, T("地面", "Floor"), fontsize=7, va="bottom", ha="left")
axb.plot([xs(xg[0]), xs(xg[-1])], [Hr] * 2, color="#9a9a9a", lw=1.0, zorder=1)
_ok = ~(sig < inst.spill_eps); _runs = []; _k = 0
while _k < len(_ok):
    if _ok[_k]:
        _a = _k
        while _k + 1 < len(_ok) and _ok[_k + 1]: _k += 1
        _runs.append((xg[_a], xg[_k]))
    _k += 1
LOBES = [(xs(a_), xs(b_)) for a_, b_ in _runs]
_m = next(i for i, (a_, b_) in enumerate(LOBES) if a_ <= 0 <= b_)
LOBES = LOBES[_m - 1:_m + 2]
assert len(LOBES) == 3
print("各红段/楔形端点(相对目标, m):", [(round(a_, 3), round(b_, 3)) for a_, b_ in LOBES], file=sys.stderr)
for a_, b_ in LOBES:
    main = a_ <= 0 <= b_
    axb.add_patch(Polygon([[txx, H], [a_, Hr], [b_, Hr]], closed=True, facecolor=C_ON, alpha=(0.18 if main else 0.07),
                          edgecolor=C_ON, lw=(0.5 if main else 0.3), zorder=2))
assert any(abs(a_ - xs(edges[0])) < 1e-9 and abs(b_ - xs(edges[1])) < 1e-9 for a_, b_ in LOBES)
_lab = {}
for j in seg_nodes:
    xj_ = xs(p[j, 0]); hit = [i for i, (a_, b_) in enumerate(LOBES) if a_ <= xj_ <= b_]
    assert bool(hit) == (Pn[j] > 0), (j, xj_, Pn[j])
    _lab[round(xj_, 2)] = (["左第一旁瓣", "主瓣", "右第一旁瓣"][hit[0]] if hit else "外")
assert _lab == {-3.0: "外", -0.6: "主瓣", 0.0: "主瓣", 0.6: "主瓣", 1.2: "外", 1.8: "右第一旁瓣"}, _lab
print("节点所在楔形:", _lab, file=sys.stderr)
axb.plot([txx, 0], [H, Hr], color=C_ON, lw=0.7, zorder=3)
axb.scatter([txx], [H], marker="v", s=40, color=C_ON, edgecolor="black", lw=0.35, zorder=5, clip_on=False)
axb.text(T(txx - 0.25, -3.3), H - 0.12, T("发射器 {}", "Transmitter {}").format(ns + 1), fontsize=T(7, 6.5), ha=T("right", "left"), va="top")
bw, bh = 0.26, 0.55
ZR = 0.66
for j in seg_nodes:
    xj = xs(p[j, 0])
    axb.scatter([xj], [Hr], s=16, color=("#e07b00" if soc[j] >= LOW else "white"), edgecolor=("black" if soc[j] >= LOW else "#b00020"), lw=0.3, zorder=5)
    axb.add_patch(Rectangle((xj - bw / 2, Hr + 0.18), bw, bh, facecolor="white", edgecolor="#333333", lw=0.4, zorder=5))
    axb.add_patch(Rectangle((xj - bw / 2, Hr + 0.18), bw, bh * soc[j], facecolor="#3a9d5d", edgecolor="none", zorder=6))
    pw = Pn[j] * 1e3
    if pw <= 0:
        axb.text(xj, ZR, "0", fontsize=7, ha="center", va="center", color="#999999", fontfamily="DejaVu Sans", zorder=7)
        continue
    axb.text(xj, ZR, f"{pw:.2f}", fontsize=7, ha="center", va="center", color=(C_ON if j == ks else "black"), fontfamily="DejaVu Sans", zorder=7)
    if j == ks:
        zt = Hr + 0.18 + bh + 0.55
        xe = txx + (xs(edges[1]) - txx) * (H - zt) / (H - Hr)
        axb.annotate(T("目标", "Target"), xy=(xj + 0.05, Hr + 0.18 + bh + 0.04), xytext=(xe + 0.25, zt), fontsize=7, ha="left", va="center", color=C_ON, zorder=7,
                     arrowprops=dict(arrowstyle="-", lw=0.5, color=C_ON, shrinkA=1, shrinkB=0))
nb = sorted(j for j in seg_nodes if j != ks and Pn[j] > 0 and abs(p[j, 0] - p[ks, 0]) < 0.61)
assert len(nb) == 2
axb.text(0, 0.24, T("溢出", "Spillover"), fontsize=7, ha="center", va="center", color="#333333")
for j in nb:
    sx = np.sign(p[j, 0] - p[ks, 0])
    axb.plot([sx * T(0.3, 0.52), xs(p[j, 0]) - sx * T(0.1, 0.05)], [0.3, 0.47], color="#333333", lw=0.5)
j0 = min(seg_nodes, key=lambda j: p[j, 0])
axb.text(xs(p[j0, 0]) + 0.2, Hr + 0.18 + bh / 2, T("电量", "Charge"), fontsize=7, ha="left", va="center", color="#3a9d5d")
axb.text(2.55, ZR, "mW", fontsize=7, ha="center", va="center", color="#333333", fontfamily="DejaVu Sans")
axb.set_ylim(-0.12, H + 0.22); axb.set_yticks([0, Hr, H]); axb.set_yticklabels(["0", "1", f"{H:.1f}"])
axb.set_ylabel(T("高度 (m)", "Height (m)"), fontsize=7.5, labelpad=1)
axb.tick_params(labelsize=7, length=2, pad=1, labelbottom=True)
axb.set_xlabel(T("沿线坐标 (m)", "Position along the conveyor (m)"), fontsize=7.5, labelpad=0)
for sp in ("top", "right"): axb.spines[sp].set_visible(False)
axb.set_title(T(f"(b) 发射器 {ns + 1} 侧视剖面与沿线功率", f"(b) Side view of transmitter {ns + 1} and power along the conveyor"), fontsize=8, pad=3)
cut = sig < inst.spill_eps
axp.semilogy(xs(xg), np.where(cut, np.nan, Pcurve * 1e3), color=C_ON, lw=0.9)
axp.semilogy(xs(xg), np.where(cut, np.maximum(Pcurve * 1e3, 1e-6), np.nan), color="#aaaaaa", lw=0.6, ls=(0, (2, 1.2)))
peak = Pcurve.max() * 1e3
for xn in edges:
    axp.axvline(xs(xn), color="#c53030", alpha=0.35, lw=0.5, ls=(0, (1.5, 1.5)), zorder=1)
for j in seg_nodes:
    if Pn[j] <= 0:
        axp.scatter([xs(p[j, 0])], [1e-3], s=14, facecolor="white", edgecolor="#999999", lw=0.8, zorder=6, clip_on=False)
    if Pn[j] > 0:
        axp.scatter([xs(p[j, 0])], [Pn[j] * 1e3], s=12, color="#e07b00", edgecolor="black", lw=0.3, zorder=5)
axp.set_ylim(1e-3, peak * 2.6); axp.set_xlim(-3.3, 3.3)
axp.set_ylabel(T("收到的功率\n(mW)", "Received\npower (mW)"), fontsize=7.5, labelpad=1, linespacing=1.1); axp.set_xlabel(T("沿线坐标,以目标节点为 0 (m)", "Position along the conveyor, target node at 0 (m)"), fontsize=7.5, labelpad=0)
axp.tick_params(labelsize=7, length=2, pad=1)
for sp in ("top", "right"): axp.spines[sp].set_visible(False)
xpk = xs(xg[np.argmax(Pcurve)]); axp.text(xpk + T(0.5, 0.3), peak, T("主瓣", "Main lobe"), fontsize=7, ha="left", va="center", color=C_ON)
mL = (xs(xg) > -1.6) & (xs(xg) < -0.95) & ~cut
xsl = xs(xg)[mL][np.argmax(Pcurve[mL])]; psl = Pcurve[mL].max() * 1e3
axp.text(xsl - 0.12, psl * 1.08, T("旁瓣", "Side lobe"), fontsize=7, ha="right", va="bottom", color=C_ON)
axp.text(1.06, 1.45e-3, T("置零段", "Set to zero"), fontsize=7, ha="right", va="bottom", color="#888888")
axp.text(3.3, peak * 2.6, T("假想节点沿线放置", "Probe node moved\nalong the line"), fontsize=T(7, 6.5), ha="right", va="top", color="#333333", linespacing=T(1.2, 1.05))

fig.savefig(os.path.join(OUTDIR, "fig_scene.pdf")); fig.savefig(os.path.join(OUTDIR, "fig_scene.png"), dpi=220)

spill_all = {int(j): float(Pn[j] * 1e3) for j in range(K) if j != ks and Pn[j] > 0}
offseg = {j: v for j, v in spill_all.items() if j not in seg_nodes}
num = dict(instance=dict(N=16, K=40, rho_net=1.0, seed=80000, method="DWS=baselines2.lyapunov(inst,0.0)", J=sel["J"]),
           tstar=t, n_avail=int(av.sum()), n_on=int(on.sum()), n_idle=int(idle.sum()), n_off=int(off.sum()),
           off_tx_1based=[int(i) + 1 for i in np.where(off)[0]], person_zone_1based=[zi + 1 for zi in zs],
           person_xy=[float(pp0[0]), float(pp0[1])], person_event={k: float(v) for k, v in evs[0].items()},
           n_low_soc=int(low.sum()), soc_min=float(soc.min()), soc_mean=float(soc.mean()),
           panel_b=dict(tx_1based=ns + 1, tx_xy=[float(x) for x in tx[ns]], target_node=ks, target_xy=[float(x) for x in p[ks]],
                        switch_discount=float(z["frac"][t, ns]),
                        P_target_mW=float(Pn[ks] * 1e3),
                        seg_nodes={int(j): dict(dx_m=float(p[j, 0] - p[ks, 0]), P_mW=float(Pn[j] * 1e3), soc=float(soc[j]),
                                                target_of_other_tx=bool(j != ks and j in set(row[row >= 0]))) for j in seg_nodes},
                        spill_nontarget_sum_mW=float(sum(spill_all.values())), spill_nontarget=spill_all, spill_off_segment=offseg,
                        halfpower_span_m=[float(hp[0] - p[ks, 0]), float(hp[1] - p[ks, 0])],
                        offset_from_plane_m=float(abs(tx[ns, 1] - y0))),
           cand_all_active=sel["cand"])
json.dump(num, open(os.path.join(OUTDIR, "fig_scene_numbers.json") if EN else os.path.join(HERE, "fig_numbers.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(num, indent=1, ensure_ascii=False))
