"""Architecture and study-overview figures for TOPOGRID (monochrome; dashed: data, solid: model, dotted: analysis).
Usage: python p8_arch.py FIGDIR"""
import sys, os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"savefig.dpi": 700, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
LS = {"data": (0, (5, 3)), "model": "solid", "analysis": (0, (1, 1.8))}
def canvas(h):
    fig, ax = plt.subplots(figsize=(7.1, h)); ax.axis("off"); return fig, ax
def helpers(ax):
    def rbox(x, y, w, h, kind): ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="k", lw=1.1, ls=LS[kind]))
    def grp(x, y, w, h, t): ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="k", lw=1.5)); ax.text(x + w / 2, y + h - 2.2, t, ha="center", va="top", fontsize=8.4)
    def tbox(x, y, w, h, kind, t, fs=6.6): rbox(x, y, w, h, kind); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.3)
    def ar(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="k", mutation_scale=9, shrinkA=0, shrinkB=0))
    return rbox, grp, tbox, ar
def legend(ax):
    hh = [Line2D([], [], color="k", lw=1.4, ls=LS[k], label=l) for k, l in [("data", "Data"), ("model", "Model"), ("analysis", "Analysis")]]
    ax.legend(handles=hh, loc="lower left", bbox_to_anchor=(0.0, -0.005), ncol=3, frameon=False, fontsize=8.6, handlelength=3.2, columnspacing=2.5)

with plt.rc_context({"font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif"}):
    # ---------------- architecture
    fig, ax = canvas(5.0); ax.set_xlim(0, 142); ax.set_ylim(-9, 98)
    rbox, grp, tbox, ar = helpers(ax)
    grp(1, 1, 38, 96, "PMU inputs")
    tbox(4, 74, 32, 15, "data", "PMU channels at buses\nwith a PMU: $|V|$, branch\n$P$ and $Q$ (60 Hz, 4 s)")
    ar(20, 74, 20, 70)
    tbox(4, 54, 32, 16, "model", "Deviation from the\npre-event steady state\n$\\tilde{x}(t)=x(t)-\\bar{x}_{0}$")
    ar(20, 54, 20, 50)
    tbox(4, 33, 32, 17, "model", "Bus tensor: $\\Delta|V_i|$,\nnet flows $\\Delta P_i,\\,\\Delta Q_i$\n(incidence sums),\nPMU flag $o_i$")
    tbox(4, 13, 32, 17, "model", "Branch tensor: $\\Delta|V|$ at\nboth ends, $\\Delta P_{ij}$, $\\Delta Q_{ij}$\n(zero if unobserved)")
    ar(20, 33, 20, 30)
    tbox(4, 3, 32, 7.5, "model", "Channel matrix (observed)", fs=6.3)
    grp(44, 34, 97, 63, "Topology view")
    tbox(47, 70, 30, 17, "model", "Bus encoder\nshared 1-D CNN,\nmean + max pool")
    tbox(47, 49, 30, 17, "model", "Branch encoder\nshared 1-D CNN,\nmean + max pool")
    tbox(81, 59.5, 24, 17, "model", "Sum at buses:\nbus code + codes\nof incident\nbranches")
    tbox(109, 59.5, 29, 17, "model", "Graph propagation\n3 layers with $\\hat{A}$\nfrom the topology,\nresiduals")
    ar(77, 78.5, 81, 70); ar(77, 57.5, 81, 66); ar(105, 68, 109, 68)
    tbox(81, 37, 27, 18, "model", "Location scores\n$s_i = w^{\\top} h_i$\nper bus")
    tbox(111, 37, 27, 18, "model", "Event-type logits\nfrom mean and\nmax of $h_i$")
    ar(115, 59.5, 94.5, 55); ar(124.5, 59.5, 124.5, 55)
    ax.plot([36, 41, 41], [41.5, 41.5, 78.5], color="k", lw=1.1); ar(41, 78.5, 47, 78.5)
    ax.plot([36, 43, 43], [21.5, 21.5, 57.5], color="k", lw=1.1); ar(43, 57.5, 47, 57.5)
    ax.add_patch(Rectangle((44, 1), 97, 29, fill=False, ec="k", lw=1.5)); ax.text(46.5, 27.6, "Channel view and fusion", ha="left", va="top", fontsize=8.4)
    tbox(47, 3.5, 40, 19, "model", "Residual 1-D CNN on all\nobserved channels\n(three residual blocks)")
    ax.plot([36, 40, 40, 47], [6.75, 6.75, 13, 13], color="k", lw=1.1)
    tbox(94, 3.5, 44, 19, "model", "Average of the logits of both\nviews: event type (5 classes)\nand location (23 buses);\njoint cross-entropy")
    ar(87, 13, 94, 13); ar(100, 37, 100, 22.5); ar(124.5, 37, 124.5, 22.5)
    legend(ax); fig.savefig(f"{OUT}/fig_architecture.png"); plt.close(fig)

    # ---------------- study overview
    fig, ax = canvas(3.6); ax.set_xlim(0, 142); ax.set_ylim(-9, 72)
    rbox, grp, tbox, ar = helpers(ax)
    grp(1, 1, 42, 70, "PSML data")
    tbox(4, 40, 36, 21, "data", "546 disturbance events\n23-bus system, 240 Hz PMUs\n5 event types, 23 locations")
    ar(22, 40, 22, 36)
    tbox(4, 5, 36, 31, "analysis", "Audit: the pre-event\noperating point does not\npredict type or location\n(no shortcut)")
    grp(48, 1, 46, 70, "Observability scenarios")
    tbox(51, 44, 40, 17, "data", "Full: 23 PMUs;\nmeasurement noise 30 dB")
    tbox(51, 23, 40, 17, "data", "Sparse: 12 and 8 PMUs,\nrandom placements")
    tbox(51, 5, 40, 14, "data", "Leave-one-day-out\n(operating shift)")
    grp(99, 1, 42, 70, "Models and analysis")
    tbox(102, 40, 36, 21, "model", "TOPOGRID vs. LightGBM,\nMiniRocket, 1-D CNN,\nResNet, GRU, transformer")
    ar(120, 40, 120, 36)
    tbox(102, 5, 36, 31, "analysis", "5-fold CV; type F1,\nlocation accuracy, hop\nerror; paired bootstrap\nwith Holm; ablations")
    ar(43, 36, 48, 36); ar(94, 36, 99, 36)
    legend(ax); fig.savefig(f"{OUT}/fig_framework.png"); plt.close(fig)
print("ok")
