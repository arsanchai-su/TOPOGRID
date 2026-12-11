"""Data figures for the PSML event study: network topology with PMU placements, example events, event map.
Usage: python p8_figs_data.py FIGDIR RESULTS"""
import os, sys, json, numpy as np, pandas as pd, matplotlib, networkx as nx
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import load, adjacency, deviation, FS
OUT, RES = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.6, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                     "savefig.dpi": 700, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
def letter(ax, s): ax.text(0.0, 1.03, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
d = load(); M = d["M"]; A = adjacency(d); n = len(d["buses"]); B = d["buses"]
G = nx.Graph(); G.add_nodes_from(range(n)); [G.add_edge(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]]
pos = nx.kamada_kawai_layout(G)
gen = sorted(set(int(b) for b in M[M.type == "gen_trip"].bus1)); gi = [d["bi"][b] for b in gen]
def mask(k, s):
    m = np.zeros(n, bool); m[np.random.default_rng(100 + s).choice(n, k, replace=False)] = True; return m
# Methods: fig_topology.png
# 1. 23-bus transmission network of PSML: buses and branches parsed from the PMU channel names (flows "from TO to").
# 2. Layout by Kamada-Kawai; squares: generator buses (locations of generator trips); filled: buses with a PMU.
# 3. (a) all buses observed; (b), (c) the first random placements with 12 and 8 PMUs used in the partial-observability study.
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.75), gridspec_kw=dict(wspace=0.05))
for ax, (mk, lab, ttl) in zip(axs, ((np.ones(n, bool), "(a)", "23 PMUs"), (mask(12, 0), "(b)", "12 PMUs"), (mask(8, 0), "(c)", "8 PMUs"))):
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.8, edge_color="#7f7f7f")
    for i in range(n):
        x, y = pos[i]; shp = "s" if i in gi else "o"
        ax.scatter([x], [y], s=60, marker=shp, facecolor="#1f4e79" if mk[i] else "white", edgecolor="#1f4e79", lw=1.0, zorder=3)
        off = (0.06, 0.04, "left", "bottom")
        ax.text(x + off[0], y + off[1], str(B[i]), fontsize=5.4, ha=off[2], va=off[3], zorder=4, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    ax.set_axis_off(); letter(ax, lab); ax.text(1.0, 1.03, ttl, transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    ax.margins(0.08)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", mfc="#1f4e79", mec="#1f4e79", label="Bus with PMU"), Line2D([], [], marker="o", ls="", mfc="white", mec="#1f4e79", label="Bus without PMU"),
     Line2D([], [], marker="s", ls="", mfc="white", mec="#1f4e79", label="Generator bus")]
fig.legend(handles=h, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.savefig(f"{OUT}/fig_topology.png"); plt.close(fig)

# example events: voltage deviation of all buses for one event of each type
TY = list(M.type.astype("category").cat.categories); NICE = {"branch_fault": "Branch fault", "branch_trip": "Branch trip", "bus_fault": "Bus fault",
                                                             "bus_trip": "Bus trip", "gen_trip": "Generator trip"}
X = d["X"]; t = np.arange(X.shape[1]) / FS; vj = [d["vidx"][b] for b in B]
# Methods: fig_events.png
# 1. One event of each type chosen as the first event of that type in the data file (no selection by appearance).
# 2. Lines: per-unit voltage magnitude of all 23 buses; dark line: the event bus; dotted: the labelled onset time.
fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.0), gridspec_kw=dict(hspace=0.5, wspace=0.5))
for k, ty in enumerate(TY):
    ax = axs.flat[k]; i = int(np.flatnonzero(M.type.values == ty)[0]); b = d["bi"][int(M.bus1[i])]
    for j in range(n): ax.plot(t, X[i, :, vj[j]], color="#c4c4c4", lw=0.5)
    ax.plot(t, X[i, :, vj[b]], color="#1f4e79", lw=1.2); ax.axvline(float(M.start[i]), color="#555", ls=":", lw=0.8)
    ax.set_title(f"({'abcde'[k]}) {NICE[ty]} at bus {B[b]}", fontsize=8, loc="left"); ax.set_ylabel("Voltage (p.u.)" if k % 3 == 0 else "")
    ax.set_xlabel("Time (s)"); ax.set_xlim(0, 4)
ax = axs.flat[5]; cnt = M.type.value_counts().reindex(TY)
ax.barh(range(5), cnt.values, color="#1f4e79", height=0.6); ax.set_yticks(range(5)); ax.set_yticklabels([NICE[c] for c in TY], fontsize=7.4)
for i, v in enumerate(cnt.values): ax.text(v + 3, i, str(v), va="center", fontsize=7)
ax.set_xlabel("Events"); ax.invert_yaxis(); ax.set_title("(f) Events per type", fontsize=8, loc="left"); ax.set_xlim(0, cnt.max() * 1.2); ax.tick_params(labelbottom=True)
fig.savefig(f"{OUT}/fig_events.png"); plt.close(fig)

# event map: type x bus counts
# Methods: fig_eventmap.png
# 1. Number of natural-oscillation events of each type at each bus in the PSML millisecond PMU data (546 events).
C = pd.crosstab(M.type, M.bus1.astype(int)).reindex(index=TY, columns=B, fill_value=0)
fig, ax = plt.subplots(figsize=(7.1, 1.9))
im = ax.imshow(C.values, cmap="Blues", aspect="auto")
for i in range(C.shape[0]):
    for j in range(C.shape[1]):
        v = C.values[i, j]
        if v: ax.text(j, i, str(v), ha="center", va="center", fontsize=6, color="white" if v > 20 else "black")
ax.set_xticks(range(n)); ax.set_xticklabels(B, rotation=90, fontsize=6.8); ax.set_yticks(range(5)); ax.set_yticklabels([NICE[c] for c in TY], fontsize=7.4)
ax.set_xlabel("Event bus"); ax.spines[:].set_visible(False); cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); cb.set_label("Events", fontsize=7)
fig.savefig(f"{OUT}/fig_eventmap.png"); plt.close(fig)
json.dump(dict(n_bus=n, n_branch=int(len(d["lines"])), n_lines_circuits=int(len(d["pj"])), gen_buses=gen, channels=int(X.shape[2]),
               samples=int(X.shape[1]), fs=FS, n_events=int(len(M)), counts=M.type.value_counts().to_dict(),
               days=sorted(set(pd.to_datetime(M.datetime).dt.day.astype(int).tolist())), per_day=pd.to_datetime(M.datetime).dt.day.value_counts().sort_index().to_dict(),
               mask12=[B[i] for i in np.flatnonzero(mask(12, 0))], mask8=[B[i] for i in np.flatnonzero(mask(8, 0))],
               onset_mean=float(M.start.astype(float).mean()), onset_max=float(M.start.astype(float).max())),
          open(f"{RES}/data_summary.json", "w"), indent=1, default=int)
print("ok")
