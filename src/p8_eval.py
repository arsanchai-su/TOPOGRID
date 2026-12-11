"""Pooled metrics, paired bootstrap tests and per-class results for the PSML event study.
Usage: python p8_eval.py RUNS RESULTS"""
import os, sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import load, adjacency
from sklearn.metrics import f1_score, confusion_matrix
RUNS, RES = sys.argv[1:3]; os.makedirs(RES, exist_ok=True)
d = load(); M = d["M"]; n = len(d["buses"]); A = adjacency(d)
yt = M.type.astype("category").cat.codes.values; TYPES = list(M.type.astype("category").cat.categories)
yl = np.array([d["bi"][int(b)] for b in M.bus1])
HOP = np.full((n, n), 99); np.fill_diagonal(HOP, 0)
for _ in range(n):
    for i in range(n):
        for j in range(n):
            if A[i, j]: HOP[i] = np.minimum(HOP[i], HOP[j] + 1)
BASES = ["LGBM", "MiniRocket", "CNN1D", "ResNet1D", "GRU", "TST"]
def pooled(sc, m, seed=0):
    fs = sorted(glob.glob(f"{RUNS}/{sc}_{m}_s{seed}_f*.npz")); D = [np.load(f) for f in fs]
    if not D: return None
    te = np.concatenate([x["te"] for x in D])
    if len(te) != len(yt): return None
    o = np.argsort(te); return np.concatenate([x["pt"] for x in D])[o], np.concatenate([x["pl"] for x in D])[o]
def metrics(pt, pl, idx=None):
    idx = np.arange(len(yt)) if idx is None else idx; a, b, t, l = pt[idx].argmax(1), pl[idx].argmax(1), yt[idx], yl[idx]
    r3 = np.argsort(-pl[idx], 1)[:, :3]; hop = HOP[b, l]
    return dict(type_acc=(a == t).mean(), type_f1=f1_score(t, a, average="macro", labels=range(len(TYPES))), loc_acc=(b == l).mean(),
                loc_f1=f1_score(l, b, average="macro", labels=np.unique(yl)), loc_top3=np.mean([l[i] in r3[i] for i in range(len(l))]),
                hop=hop.mean(), within1=(hop <= 1).mean())
scen = sorted({os.path.basename(f).split("_")[0] for f in glob.glob(f"{RUNS}/*.npz")})
scen = sorted({"_".join(os.path.basename(f).split("_")[:2]) if os.path.basename(f).startswith("pmu") else os.path.basename(f).split("_")[0] for f in glob.glob(f"{RUNS}/*.npz")})
rows = []; P = {}
for sc in scen:
    models = sorted({os.path.basename(f)[len(sc) + 1:].rsplit("_s", 1)[0] for f in glob.glob(f"{RUNS}/{sc}_*.npz")})
    for m in models:
        for seed in range(3):
            r = pooled(sc, m, seed)
            if r is None: continue
            P[(sc, m, seed)] = r; rows.append(dict(scenario=sc, model=m, seed=seed, **metrics(*r)))
R = pd.DataFrame(rows); R.to_csv(f"{RES}/pooled_all.csv", index=False)
S0 = R[R.seed == 0].copy(); S0["group"] = S0.scenario.str.replace(r"_\d+$", "", regex=True)
G = S0.groupby(["group", "model"]).mean(numeric_only=True).drop(columns="seed").reset_index(); G.to_csv(f"{RES}/summary.csv", index=False)
R[R.scenario == "full"].drop(columns="scenario").groupby("model").agg(["mean", "std", "count"]).to_csv(f"{RES}/seeds_full.csv")
# paired bootstrap: TOPOGRID vs each baseline per scenario (seed 0), placements pooled
rng = np.random.default_rng(0); B = 2000; bt = []
for grp in sorted(S0.group.unique()):
    scs = [s for s in scen if s == grp or s.startswith(grp + "_")]
    for b in BASES:
        if not all((s, "TOPOGRID", 0) in P and (s, b, 0) in P for s in scs): continue
        for met in ("type_f1", "loc_acc", "type_acc"):
            diffs = np.zeros(B); obs = []
            for s in scs:
                pT, pB = P[(s, "TOPOGRID", 0)], P[(s, b, 0)]
                obs.append(metrics(*pT)[met] - metrics(*pB)[met])
            obs = float(np.mean(obs))
            for k in range(B):
                idx = rng.integers(0, len(yt), len(yt)); dk = []
                for s in scs:
                    pT, pB = P[(s, "TOPOGRID", 0)], P[(s, b, 0)]; dk.append(metrics(*pT, idx)[met] - metrics(*pB, idx)[met])
                diffs[k] = np.mean(dk)
            p = (np.sum(diffs <= 0) + 1) / (B + 1)
            bt.append(dict(group=grp, baseline=b, metric=met, diff=obs, lo=np.percentile(diffs, 2.5), hi=np.percentile(diffs, 97.5), p=p))
BT = pd.DataFrame(bt)
if len(BT):
    BT["p_holm"] = np.nan
    for (g_, m_), q in BT.groupby(["group", "metric"]):
        o = q.p.sort_values(); k = len(o); adj = np.maximum.accumulate([min(1, (k - i) * v) for i, v in enumerate(o.values)])
        BT.loc[o.index, "p_holm"] = adj
BT.to_csv(f"{RES}/bootstrap.csv", index=False)
# median training time per fold (full observability, seed 0)
rt = []
for f in glob.glob(f"{RUNS}/full_*_s0_f*.npz"):
    m = os.path.basename(f)[5:].rsplit("_s", 1)[0]; rt.append(dict(model=m, sec=float(np.load(f)["sec"])))
pd.DataFrame(rt).groupby("model").sec.agg(["median", "min", "max"]).reset_index().to_csv(f"{RES}/runtime.csv", index=False)
# per-class and confusion (full, seed 0)
cm = {}
for m in ["TOPOGRID", "CNN1D", "MiniRocket", "LGBM"]:
    if ("full", m, 0) in P:
        pt, pl = P[("full", m, 0)]; cm[m] = confusion_matrix(yt, pt.argmax(1), labels=range(len(TYPES))).tolist()
        pc = []
        for c in range(len(TYPES)):
            s = yt == c; pc.append(dict(model=m, type=TYPES[c], n=int(s.sum()), type_recall=(pt[s].argmax(1) == c).mean(), loc_acc=(pl[s].argmax(1) == yl[s]).mean()))
        pd.DataFrame(pc).to_csv(f"{RES}/perclass_{m}.csv", index=False)
pt_rows = []
for (sc, m, seed), (pt, pl) in P.items():
    if seed or sc not in ("full", "pmu8_0", "pmu12_0"): continue
    for c in range(len(TYPES)):
        s = yt == c; pt_rows.append(dict(scenario=sc, model=m, type=TYPES[c], loc_acc=(pl[s].argmax(1) == yl[s]).mean(), type_recall=(pt[s].argmax(1) == c).mean()))
pd.DataFrame(pt_rows).to_csv(f"{RES}/pertype.csv", index=False)
json.dump(dict(types=TYPES, cm=cm, buses=d["buses"], n_events=int(len(yt)), counts=M.type.value_counts().to_dict()), open(f"{RES}/info.json", "w"), indent=1)
print(G.round(3).to_string())
