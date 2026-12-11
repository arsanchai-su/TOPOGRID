"""Load PSML millisecond-level PMU events into arrays. Usage: python load.py PMU_ROOT OUT.npz"""
import os, sys, re, numpy as np, pandas as pd
root, out = sys.argv[1], sys.argv[2]
def info(f):
    return {l.split(',')[0].strip(): l.split(',', 1)[1].strip() for l in open(f) if ',' in l}
recs = []; Xs = []; Ds = []; cols = None
for grp in ["Natural Oscillation", "Forced Oscillation"]:
    g = os.path.join(root, grp)
    for r in sorted(os.listdir(g), key=lambda s: int(s.split('_')[1])):
        fi, ft, fd = (os.path.join(g, r, n) for n in ("info.csv", "trans.csv", "dist.csv"))
        if not (os.path.exists(fi) and os.path.exists(ft) and os.path.exists(fd)): continue
        d = info(fi); t = pd.read_csv(ft, skipinitialspace=True); s = pd.read_csv(fd, skipinitialspace=True)
        c = [x.strip() for x in t.columns[1:]]
        if cols is None: cols = c; dcols = [x.strip() for x in s.columns[1:]]
        if c != cols or t.shape[0] != 960: print("skip", grp, r, t.shape); continue
        Xs.append(t.values[:, 1:].astype(np.float32)); Ds.append(s.values[:960, 1:].astype(np.float32))
        d.update(group=grp.split()[0], row=r); recs.append(d)
M = pd.DataFrame(recs); X = np.stack(Xs); Dd = np.stack(Ds)
np.savez_compressed(out, X=X, D=Dd, cols=np.array(cols), dcols=np.array(dcols))
M.to_csv(out.replace(".npz", "_meta.csv"), index=False)
print(X.shape, Dd.shape, M.group.value_counts().to_dict())
