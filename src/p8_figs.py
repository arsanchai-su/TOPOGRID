"""Result figures for the PSML event study. Usage: python p8_figs.py RUNS RESULTS FIGDIR"""
import os, sys, glob, json, numpy as np, pandas as pd, matplotlib, networkx as nx
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import load, adjacency
RUNS, RES, OUT = sys.argv[1:4]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "savefig.dpi": 700, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
def letter(ax, s): ax.text(0.0, 1.03, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
d = load(); M = d["M"]; n = len(d["buses"]); A = adjacency(d); B = d["buses"]
yt = M.type.astype("category").cat.codes.values; TYPES = list(M.type.astype("category").cat.categories)
yl = np.array([d["bi"][int(b)] for b in M.bus1])
NICE = {"branch_fault": "Branch fault", "branch_trip": "Branch trip", "bus_fault": "Bus fault", "bus_trip": "Bus trip", "gen_trip": "Generator trip"}
BASES = ["LGBM", "MiniRocket", "CNN1D", "ResNet1D", "GRU", "TST"]
NAME = {"LGBM": "LightGBM", "MiniRocket": "MiniRocket", "CNN1D": "1-D CNN", "ResNet1D": "ResNet-1D", "GRU": "BiGRU", "TST": "Transformer",
        "TOPOGRID": "TOPOGRID", "TOPOGRID-noedge": "w/o branch encoder", "TOPOGRID-nograph": "w/o graph propagation", "TOPOGRID-topo": "topology view only"}
COL = {"LGBM": "#bdbdbd", "MiniRocket": "#8fb3d9", "CNN1D": "#7fbf7f", "ResNet1D": "#e6a96b", "GRU": "#c9a0dc", "TST": "#d9d98c", "TOPOGRID": "#111111"}
G = pd.read_csv(f"{RES}/summary.csv"); BT = pd.read_csv(f"{RES}/bootstrap.csv"); R = pd.read_csv(f"{RES}/pooled_all.csv")
def val(grp, m, col):
    q = G[(G.group == grp) & (G.model == m)]; return float(q[col].iloc[0]) if len(q) else np.nan
def pooled(sc, m, seed=0):
    fs = sorted(glob.glob(f"{RUNS}/{sc}_{m}_s{seed}_f*.npz")); D = [np.load(f) for f in fs]
    if not D: return None
    te = np.concatenate([x["te"] for x in D]); o = np.argsort(te)
    return np.concatenate([x["pt"] for x in D])[o], np.concatenate([x["pl"] for x in D])[o]
ms = [m for m in BASES + ["TOPOGRID"] if not np.isnan(val("full", m, "type_f1"))]

# ---- full-observability comparison
# Methods: fig_full.png
# 1. Full observability (23 PMUs), five-fold cross-validation, pooled out-of-fold predictions (546 events), seed 0.
# 2. Bars: event-type macro-F1, location accuracy and location top-3 accuracy for each detector.
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, (col, lab, ttl) in zip(axs, (("type_f1", "(a)", "Event type: macro-F1"), ("loc_acc", "(b)", "Location: accuracy"), ("loc_top3", "(c)", "Location: top-3 accuracy"))):
    v = [val("full", m, col) for m in ms]; yy = np.arange(len(ms))[::-1]
    ax.barh(yy, v, color=[COL[m] for m in ms], height=0.65)
    for k, x in zip(yy, v): ax.text(x + 0.004, k, f"{x:.3f}", va="center", fontsize=6.8)
    lo = np.nanmin(v); ax.set_xlim(max(0, lo - 0.08), min(1.0, np.nanmax(v) + 0.06)); ax.set_xlabel(ttl, fontsize=8); letter(ax, lab)
axs[0].set_yticks(np.arange(len(ms))[::-1]); axs[0].set_yticklabels([NAME[m] for m in ms])
fig.savefig(f"{OUT}/fig_full.png"); plt.close(fig)

# ---- confusion matrices
# Methods: fig_confusion.png
# 1. Full observability, pooled out-of-fold event-type predictions; rows normalized to the true class (recall).
cms = [m for m in ("ResNet1D", "TOPOGRID") if pooled("full", m) is not None]
fig, axs = plt.subplots(1, len(cms), figsize=(7.1, 3.0), gridspec_kw=dict(wspace=0.55))
for ax, m, lab in zip(np.atleast_1d(axs), cms, "ab"):
    pt, _ = pooled("full", m); C = np.zeros((5, 5))
    for a, b in zip(yt, pt.argmax(1)): C[a, b] += 1
    Cn = C / C.sum(1, keepdims=True); ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5): ax.text(j, i, f"{int(C[i,j])}", ha="center", va="center", fontsize=7, color="white" if Cn[i, j] > 0.55 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels([NICE[t] for t in TYPES], rotation=40, ha="right", fontsize=7); ax.set_yticks(range(5))
    ax.set_yticklabels([NICE[t] for t in TYPES], fontsize=7); ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.spines[:].set_visible(False)
    letter(ax, f"({lab})"); ax.text(1.0, 1.03, NAME[m], transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)
fig.savefig(f"{OUT}/fig_confusion.png"); plt.close(fig)

# ---- bootstrap forest plot
# Methods: fig_bootstrap.png
# 1. Paired bootstrap over events (2,000 resamples) of the difference TOPOGRID minus baseline; sparse scenarios average both placements.
# 2. Points: observed difference; bars: 95% interval; dark: Holm-adjusted p < 0.05 within scenario and metric.
groups = [g for g in ["full", "noise30", "pmu12", "pmu8", "lodo"] if g in set(BT.group)]
GN = {"full": "Full", "noise30": "Noise 30 dB", "pmu12": "12 PMUs", "pmu8": "8 PMUs", "lodo": "Leave-one-day-out"}
fig, axs = plt.subplots(1, 2, figsize=(7.1, 0.19 * 3.6 * len(groups) + 0.8), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, met, lab in zip(axs, ("type_f1", "loc_acc"), ("(a)", "(b)")):
    yy = 0; ticks = []; lbs = []
    for g in groups:
        q = BT[(BT.group == g) & (BT.metric == met)].set_index("baseline")
        for b in [x for x in ("MiniRocket", "TST", "ResNet1D") if x in q.index]:
            r = q.loc[b]; c = "#1f4e79" if r.p_holm < 0.05 and r["diff"] > 0 else "#9e9e9e"
            ax.plot([r.lo, r.hi], [yy, yy], color=c, lw=1.6); ax.plot(r["diff"], yy, "o", color=c, ms=3.5); ticks.append(yy); lbs.append(f"{GN[g]}: {NAME[b]}"); yy += 1
        yy += 0.6
    ax.axvline(0, color="k", lw=0.7); ax.set_xlabel(("Δ type macro-F1" if met == "type_f1" else "Δ location accuracy") + ", TOPOGRID − baseline"); letter(ax, lab)
axs[0].set_yticks(ticks); axs[0].set_yticklabels(lbs, fontsize=6.8); axs[0].invert_yaxis()
fig.savefig(f"{OUT}/fig_bootstrap.png"); plt.close(fig)

# ---- observability curves
# Methods: fig_observability.png
# 1. Number of PMUs 23 (full), 12 and 8 (random placements, metrics averaged over placements); same folds for all detectors.
obs = [("full", 23), ("pmu12", 12), ("pmu8", 8)]; obs = [o for o in obs if o[0] in set(G.group)]
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.5), gridspec_kw=dict(wspace=0.35))
for ax, (col, lab, yl_) in zip(axs, (("type_f1", "(a)", "Event-type macro-F1"), ("loc_acc", "(b)", "Location accuracy"), ("hop", "(c)", "Mean hop error"))):
    for m in [x for x in BASES if x != "GRU"] + ["TOPOGRID"]:
        xs = [k for g, k in obs if not np.isnan(val(g, m, col))]; vs = [val(g, m, col) for g, k in obs if not np.isnan(val(g, m, col))]
        if xs: ax.plot(xs, vs, marker="o", ms=3.5, lw=1.6 if m == "TOPOGRID" else 0.9, color=COL[m], label=NAME[m])
    ax.set_xlabel("Number of PMUs"); ax.set_ylabel(yl_); ax.set_xticks([8, 12, 23]); letter(ax, lab)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.08))
fig.savefig(f"{OUT}/fig_observability.png"); plt.close(fig)

# ---- hop-distance distribution
# Methods: fig_hops.png
# 1. Graph distance (number of branches) between predicted and true event bus; pooled out-of-fold predictions.
HOP = np.full((n, n), 99); np.fill_diagonal(HOP, 0)
for _ in range(n):
    for i in range(n):
        for j in range(n):
            if A[i, j]: HOP[i] = np.minimum(HOP[i], HOP[j] + 1)
scs = [s for s in ("full", "pmu8_0") if pooled(s, "TOPOGRID") is not None]
fig, axs = plt.subplots(len(scs), 1, figsize=(3.5, 4.6), sharex=True, gridspec_kw=dict(hspace=0.35))
for ax, s, lab in zip(np.atleast_1d(axs), scs, "ab"):
    mm = [m for m in ["LGBM", "MiniRocket", "CNN1D", "ResNet1D", "TOPOGRID"] if pooled(s, m) is not None]; w = 0.8 / len(mm)
    for j, m in enumerate(mm):
        _, pl = pooled(s, m); h = HOP[pl.argmax(1), yl]; v = [np.mean(h == 0), np.mean(h == 1), np.mean(h == 2), np.mean(h >= 3)]
        ax.bar(np.arange(4) + (j - (len(mm) - 1) / 2) * w, v, w, color=COL[m], label=NAME[m])
    ax.set_xticks(range(4)); ax.set_xticklabels(["0 (correct)", "1", "2", "≥3"]); ax.set_xlabel("Hop distance to the true bus" if lab == "b" else ""); letter(ax, f"({lab})"); ax.set_ylabel("Share of events (log)")
    ax.text(1.0, 1.03, {"full": "23 PMUs", "pmu8_0": "8 PMUs"}[s], transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5); ax.set_yscale("log"); ax.set_ylim(0.002, 1.2)
np.atleast_1d(axs)[0].legend(frameon=False, loc="upper right", fontsize=6.6)
fig.savefig(f"{OUT}/fig_hops.png"); plt.close(fig)

# ---- robustness: noise and leave-one-day-out
# Methods: fig_robust.png
# 1. Noise 30 dB: white Gaussian noise at 30 dB SNR per channel added to all events; leave-one-day-out: train on three days, test on the fourth.
rg = [g for g in ("noise30", "lodo") if g in set(G.group)]
if rg:
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.6), gridspec_kw=dict(hspace=0.35))
    for ax, col, lab, ttl in ((axs[0], "type_f1", "(a)", "Event-type macro-F1"), (axs[1], "loc_acc", "(b)", "Location accuracy")):
        mm = [m for m in [x for x in BASES if x != "GRU"] + ["TOPOGRID"]]; w = 0.8 / len(mm)
        for j, m in enumerate(mm):
            ax.bar(np.arange(len(rg)) + (j - (len(mm) - 1) / 2) * w, [val(g, m, col) for g in rg], w, color=COL[m], label=NAME[m])
        ax.set_xticks(range(len(rg))); ax.set_xticklabels([GN[g] for g in rg]); ax.set_ylabel(ttl); letter(ax, lab)
        ax.set_ylim(0.5, 1.0)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=6.8)
    fig.savefig(f"{OUT}/fig_robust.png"); plt.close(fig)

# ---- ablation
# Methods: fig_ablation.png
# 1. TOPOGRID and variants without the branch encoder, without graph propagation (identity adjacency) and with the topology view only;
#    ResNet-1D is the channel view alone. Full observability; seed 0.
ab = ["TOPOGRID", "TOPOGRID-noedge", "TOPOGRID-nograph", "TOPOGRID-topo", "ResNet1D"]
sc_ab = [s for s in ("full", "pmu8_0") if pooled(s, "TOPOGRID-noedge") is not None]
if sc_ab:
    fig, axs = plt.subplots(2 * len(sc_ab), 1, figsize=(3.5, 2.1 * len(sc_ab) * 2), squeeze=False, gridspec_kw=dict(hspace=0.55)); axs = axs.reshape(len(sc_ab), 2)
    rr = pd.read_csv(f"{RES}/pooled_all.csv")
    for i, s in enumerate(sc_ab):
        for j, col in enumerate(("type_f1", "loc_acc")):
            ax = axs[i, j]; q = rr[(rr.scenario == s) & (rr.seed == 0)].set_index("model")
            mm = [m for m in ab if m in q.index]; v = [q.loc[m, col] for m in mm]; yy = np.arange(len(mm))[::-1]
            ax.barh(yy, v, color=["#111" if m == "TOPOGRID" else "#1f4e79" if m == "ResNet1D" else "#bdbdbd" for m in mm], height=0.62)
            for k, x in zip(yy, v): ax.text(x + 0.003, k, f"{x:.3f}", va="center", fontsize=6.8)
            ax.set_xlim(min(v) - 0.05, max(v) + 0.04); ax.set_yticks(yy); ax.set_yticklabels(["TOPOGRID (full model)" if m == "TOPOGRID" else "Channel view only (ResNet-1D)" if m == "ResNet1D" else NAME[m] for m in mm], fontsize=7)
            ax.set_xlabel(("Event-type macro-F1" if col == "type_f1" else "Location accuracy") + (" — 23 PMUs" if s == "full" else " — 8 PMUs"), fontsize=7.6)
            letter(ax, f"({'abcd'[2*i+j]})")
    fig.savefig(f"{OUT}/fig_ablation.png"); plt.close(fig)

# ---- per-type location accuracy
# Methods: fig_pertype.png
# 1. Full observability and 8 PMUs: location accuracy within each true event type; pooled out-of-fold predictions.
scs = [s for s in ("full", "pmu8_0") if pooled(s, "TOPOGRID") is not None]
fig, axs = plt.subplots(len(scs), 1, figsize=(3.5, 4.8), sharex=True, gridspec_kw=dict(hspace=0.35))
for ax, s, lab in zip(np.atleast_1d(axs), scs, "ab"):
    mm = [m for m in ["LGBM", "MiniRocket", "CNN1D", "ResNet1D", "TOPOGRID"] if pooled(s, m) is not None]; w = 0.8 / len(mm)
    for j, m in enumerate(mm):
        _, pl = pooled(s, m); v = [np.mean(pl[yt == c].argmax(1) == yl[yt == c]) for c in range(5)]
        ax.bar(np.arange(5) + (j - (len(mm) - 1) / 2) * w, v, w, color=COL[m], label=NAME[m])
    ax.set_xticks(range(5)); ax.set_xticklabels([NICE[t].replace(" ", "\n") for t in TYPES], fontsize=7); letter(ax, f"({lab})"); ax.set_ylim(0.3, 1.02)
    ax.text(1.0, 1.03, {"full": "23 PMUs", "pmu8_0": "8 PMUs"}[s], transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5)
[a.set_ylabel("Location accuracy") for a in np.atleast_1d(axs)]
h, l = np.atleast_1d(axs)[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=6.8)
fig.savefig(f"{OUT}/fig_pertype.png"); plt.close(fig)

# ---- location probability maps
# Methods: fig_maps.png
# 1. TOPOGRID location probabilities for three test events (8 PMUs): the first correctly located event of three types.
# 2. Node shade: predicted probability; ring: true event bus; squares: generator buses; filled outline: PMU bus.
s = "pmu8_0"
if pooled(s, "TOPOGRID") is not None:
    pt, pl = pooled(s, "TOPOGRID"); mk = np.load(sorted(glob.glob(f"{RUNS}/{s}_TOPOGRID_s0_f*.npz"))[0])["mask"]
    Gg = nx.Graph(); Gg.add_nodes_from(range(n)); [Gg.add_edge(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]]; pos = nx.kamada_kawai_layout(Gg)
    gen = set(d["bi"][int(b)] for b in M[M.type == "gen_trip"].bus1)
    pick = []
    for ty in ("bus_fault", "branch_trip", "gen_trip"):
        c = TYPES.index(ty); cand = np.flatnonzero((yt == c) & (pl.argmax(1) == yl) & (~mk[yl]))
        if len(cand) == 0: cand = np.flatnonzero((yt == c) & (pl.argmax(1) == yl))
        pick.append(int(cand[0]))
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.7), gridspec_kw=dict(wspace=0.05))
    for ax, i, lab in zip(axs, pick, "abc"):
        nx.draw_networkx_edges(Gg, pos, ax=ax, width=0.7, edge_color="#9e9e9e")
        for j in range(n):
            x, y = pos[j]; p = pl[i, j]
            ax.scatter([x], [y], s=70, marker="s" if j in gen else "o", c=[[1 - 0.88 * p, 1 - 0.7 * p, 1 - 0.52 * p]], edgecolor="k", lw=1.0 if mk[j] else 0.4, zorder=3)
        tx, ty_ = pos[yl[i]]; ax.scatter([tx], [ty_], s=230, facecolor="none", edgecolor="k", lw=1.2, zorder=4)
        ax.set_axis_off(); letter(ax, f"({lab})")
        ax.text(1.0, 1.03, f"{NICE[TYPES[yt[i]]]} at bus {B[yl[i]]}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8)
        ax.text(0.02, -0.02, f"p(true bus) = {pl[i, yl[i]]:.2f}", transform=ax.transAxes, fontsize=7.2)
    fig.savefig(f"{OUT}/fig_maps.png"); plt.close(fig)
    json.dump(dict(picks=[dict(event=int(i), type=TYPES[yt[i]], bus=int(B[yl[i]]), p_true=float(pl[i, yl[i]]), observed=bool(mk[yl[i]])) for i in pick]), open(f"{RES}/maps.json", "w"), indent=1)
print("figures ok")
