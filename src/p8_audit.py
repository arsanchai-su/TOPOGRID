"""Operating-point audit: gradient boosting on summary statistics of (i) the first five samples, (ii) the pre-event window,
(iii) the deviation after the labelled onset. Same folds as the main study. Usage: python p8_audit.py RESULTS"""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import load, FS
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
RES = sys.argv[1]; d = load(); M = d["M"]; X = d["X"]
yt = M.type.astype("category").cat.codes.values; yl = np.array([d["bi"][int(b)] for b in M.bus1])
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, yt))
def st(W): return np.c_[W.mean(1), W.std(1), W.max(1) - W.min(1)]
first = st(X[:, :5]); pre = np.zeros_like(first); post = np.zeros_like(first)
for i in range(len(X)):
    s = max(int(float(M.start[i]) * FS), 5); w0 = X[i, :s]; pre[i] = st(w0[None])[0]; post[i] = st((X[i, s:] - w0.mean(0))[None])[0]
rows = []
for name, F in (("First five samples (before any onset)", first), ("Whole pre-event window", pre), ("Deviation after labeled onset", post)):
    r = dict(view=name)
    for y, key in ((yt, "type"), (yl, "loc")):
        p = np.zeros(len(y), int)
        for tr, te in folds:
            p[te] = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, verbose=-1, n_jobs=1).fit(F[tr], y[tr]).predict(F[te])
        r[f"{key}_acc"] = (p == y).mean(); r[f"{key}_f1"] = f1_score(y, p, average="macro")
    rows.append(r); print(r)
pd.DataFrame(rows).to_csv(f"{RES}/audit.csv", index=False)
print("majority type", np.bincount(yt).max() / len(yt), "majority bus", np.bincount(yl).max() / len(yl))
