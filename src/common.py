"""Shared data handling for the PSML PMU event study."""
import re, numpy as np, pandas as pd
FS = 240
def load(path="/home/claude/p8/data_pmu.npz"):
    Z = np.load(path, allow_pickle=True); X = Z["X"]; cols = [str(c) for c in Z["cols"]]
    M = pd.read_csv(path.replace(".npz", "_meta.csv"))
    nat = (M.group == "Natural").values
    X, M = X[nat], M[nat].reset_index(drop=True)
    buses = []; vidx = {}; br = []
    for j, c in enumerate(cols):
        if c.startswith("VOLT"):
            b = int(c.split()[1]); buses.append(b); vidx[b] = j
    for j, c in enumerate(cols):
        m = re.match(r"(POWR|VARS) (\d+) TO (\d+) CKT '(\S*)", c)
        if m: br.append((m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), j))
    bi = {b: i for i, b in enumerate(buses)}
    lines = sorted({(f, t, k) for _, f, t, k, _ in br})
    pj = {(f, t, k): j for q, f, t, k, j in br if q == "POWR"}; qj = {(f, t, k): j for q, f, t, k, j in br if q == "VARS"}
    return dict(X=X, M=M, cols=cols, buses=buses, bi=bi, vidx=vidx, lines=lines, pj=pj, qj=qj)

def adjacency(d):
    n = len(d["buses"]); A = np.zeros((n, n), np.float32)
    for f, t, k in d["lines"]:
        A[d["bi"][f], d["bi"][t]] = A[d["bi"][t], d["bi"][f]] = 1
    return A

def deviation(X, base=10):
    """Deviation from the steady state of the first `base` samples (before the earliest event onset)."""
    return X - X[:, :base].mean(1, keepdims=True)

def node_tensor(d, Xd, mask=None):
    """Per-bus channels: voltage deviation, net active and reactive flow deviation leaving the bus (sum over incident
    branches, sign by direction). mask: boolean per bus, True if a PMU is installed (unobserved channels set to 0)."""
    n = len(d["buses"]); N, T, _ = Xd.shape; out = np.zeros((N, n, 3, T), np.float32)
    for b, j in d["vidx"].items(): out[:, d["bi"][b], 0] = Xd[:, :, j]
    for (f, t, k), j in d["pj"].items():
        out[:, d["bi"][f], 1] += Xd[:, :, j]; out[:, d["bi"][t], 1] -= Xd[:, :, j]
        out[:, d["bi"][f], 2] += Xd[:, :, d["qj"][(f, t, k)]]; out[:, d["bi"][t], 2] -= Xd[:, :, d["qj"][(f, t, k)]]
    return out

def observed_channels(d, mask):
    """Raw channel indices observable with PMUs at buses where mask is True: bus voltages at PMU buses and the flows of
    every branch with a PMU at either end."""
    keep = [d["vidx"][b] for b in d["buses"] if mask[d["bi"][b]]]
    for (f, t, k), j in d["pj"].items():
        if mask[d["bi"][f]] or mask[d["bi"][t]]: keep += [j, d["qj"][(f, t, k)]]
    return sorted(keep)
