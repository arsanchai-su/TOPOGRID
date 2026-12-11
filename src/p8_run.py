"""PSML millisecond PMU events: joint event-type classification and event localization under full and partial PMU
observability. Usage: python p8_run.py OUTDIR SCENARIOS MODELS   (env SEEDS=0,1,2)
Scenarios: full | noise30 | pmuK_P (K PMUs, placement seed P) | lodo (leave-one-day-out, full observability)."""
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import RidgeClassifierCV
torch.set_num_threads(2)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SCEN = sys.argv[2].split(","); MODELS = sys.argv[3].split(",")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0").split(",")]
d = load(); M = d["M"]; n = len(d["buses"]); A = adjacency(d)
X0 = deviation(d["X"]); N, T0, C0 = X0.shape; DS = 4
X0 = X0[:, :T0 // DS * DS].reshape(N, -1, DS, C0).mean(2)          # 240 Hz -> 60 Hz
yt = M.type.astype("category").cat.codes.values; TYPES = list(M.type.astype("category").cat.categories)
yl = np.array([d["bi"][int(b)] for b in M.bus1]); day = pd.to_datetime(M.datetime).dt.day.values
HOP = np.full((n, n), 99); [HOP.__setitem__((i, i), 0) for i in range(n)]
for _ in range(n):
    for i in range(n):
        for j in range(n):
            if A[i, j]: HOP[i] = np.minimum(HOP[i], HOP[j] + 1)

def scenario(sc):
    rng = np.random.default_rng(0); X = X0.copy(); mask = np.ones(n, bool)
    if sc.startswith("noise"):
        snr = float(sc[5:]); p = (X0 ** 2).mean((0, 1)); X = X + np.random.default_rng(1).normal(0, 1, X.shape) * np.sqrt(p / 10 ** (snr / 10))[None, None]
    if sc.startswith("pmu"):
        k, s = map(int, sc[3:].split("_")); mask = np.zeros(n, bool); mask[np.random.default_rng(100 + s).choice(n, k, replace=False)] = True
    folds = ([(np.flatnonzero(day != dd), np.flatnonzero(day == dd)) for dd in sorted(set(day))] if sc == "lodo"
             else list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, yt)))
    return X.astype(np.float32), mask, folds

# ---------------------------------------------------------------- models
class Heads(nn.Module):
    def __init__(s, h):
        super().__init__(); s.t = nn.Linear(h, len(TYPES)); s.l = nn.Linear(h, n)
    def forward(s, z): return s.t(z), s.l(z)
class CNN1D(nn.Module):
    def __init__(s, c, h=64):
        super().__init__()
        s.f = nn.Sequential(nn.Conv1d(c, h, 7, padding=3), nn.BatchNorm1d(h), nn.GELU(), nn.Conv1d(h, h, 5, padding=2), nn.BatchNorm1d(h), nn.GELU(),
                            nn.Conv1d(h, h, 3, padding=1), nn.BatchNorm1d(h), nn.GELU()); s.h = Heads(2 * h)
    def forward(s, x): z = s.f(x.transpose(1, 2)); return s.h(torch.cat([z.mean(-1), z.amax(-1)], 1))
class ResNet1D(nn.Module):
    """Residual network for time-series classification (three residual blocks with 8-5-3 kernels)."""
    def __init__(s, c, h=64):
        super().__init__(); s.b = nn.ModuleList(); ci = c
        for _ in range(3):
            s.b.append(nn.ModuleList([nn.Sequential(nn.Conv1d(ci, h, 7, padding=3), nn.BatchNorm1d(h), nn.ReLU(), nn.Conv1d(h, h, 5, padding=2),
                                                    nn.BatchNorm1d(h), nn.ReLU(), nn.Conv1d(h, h, 3, padding=1), nn.BatchNorm1d(h)),
                                      nn.Sequential(nn.Conv1d(ci, h, 1), nn.BatchNorm1d(h))])); ci = h
        s.h = Heads(h)
    def forward(s, x):
        z = x.transpose(1, 2)
        for f, sk in s.b: z = F.relu(f(z) + sk(z))
        return s.h(z.mean(-1))
class GRU(nn.Module):
    def __init__(s, c, h=64):
        super().__init__(); s.r = nn.GRU(c, h, 1, batch_first=True, bidirectional=True); s.h = Heads(4 * h)
    def forward(s, x): z, _ = s.r(x); return s.h(torch.cat([z.mean(1), z.amax(1)], 1))
class TST(nn.Module):
    """Small transformer encoder on patches of 4 samples."""
    def __init__(s, c, h=64, T=240):
        super().__init__(); s.p = nn.Linear(c * 4, h); s.pos = nn.Parameter(torch.zeros(1, T // 4, h))
        s.e = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, 0.1, batch_first=True), 2); s.h = Heads(h)
    def forward(s, x):
        B, T, c = x.shape; z = s.p(x[:, :T // 4 * 4].reshape(B, T // 4, 4 * c)) + s.pos[:, :T // 4]
        return s.h(s.e(z).mean(1))
class TOPO(nn.Module):
    """TOPOGRID: shared temporal encoder per bus on (voltage, net active and reactive flow, PMU flag), graph propagation
    over the network topology, node-level location scores and a pooled event-type head."""
    def __init__(s, Ahat, cin=4, h=32, graph=True, edges=False):
        super().__init__(); s.register_buffer("A", torch.tensor(Ahat)); s.graph = graph; s.edges = edges
        if edges:
            s.register_buffer("I", torch.tensor(INC))
            s.eenc = nn.Sequential(nn.Conv1d(4, h, 7, padding=3), nn.GELU(), nn.Conv1d(h, h, 5, stride=2, padding=2), nn.GELU(),
                                   nn.Conv1d(h, h, 5, stride=2, padding=2), nn.GELU()); s.ep = nn.Linear(2 * h, 2 * h)
        s.enc = nn.Sequential(nn.Conv1d(cin, h, 7, padding=3), nn.GELU(), nn.Conv1d(h, h, 5, stride=2, padding=2), nn.GELU(),
                              nn.Conv1d(h, h, 5, stride=2, padding=2), nn.GELU())
        s.g = nn.ModuleList([nn.Linear(2 * h, h), nn.Linear(h, h), nn.Linear(h, h)]); s.loc = nn.Linear(h, 1)
        s.typ = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, len(TYPES)))
    def forward(s, x, xe=None):  # x: B, n, cin, T; xe: B, E, 4, T
        B, n_, c, T = x.shape; z = s.enc(x.reshape(B * n_, c, T)); z = torch.cat([z.mean(-1), z.amax(-1)], 1).reshape(B, n_, -1)
        if s.edges:
            E = xe.shape[1]; ze = s.eenc(xe.reshape(B * E, 4, T)); ze = torch.cat([ze.mean(-1), ze.amax(-1)], 1).reshape(B, E, -1)
            z = z + s.I @ s.ep(ze)                                            # branch messages aggregated at both terminal buses
        for i, g in enumerate(s.g):
            u = g(z); u = s.A @ u if s.graph else u; z = F.gelu(u) + (z if i else 0)
        return s.typ(torch.cat([z.mean(1), z.amax(1)], 1)), s.loc(z).squeeze(-1)

class TOPOGRID(nn.Module):
    """Dual-view network: a topology view (TOPO, bus-level encoders and graph propagation) and a channel view (residual
    1-D CNN on all observed PMU channels). Event-type logits are averaged over the two views; location logits combine the node scores
    of the topology view with a location head of the channel view."""
    def __init__(s, Ahat, c, h=32, graph=True, view="both", edges=True):
        super().__init__(); s.topo = TOPO(Ahat, h=h, graph=graph, edges=edges); s.chan = ResNet1D(c); s.view = view
    def forward(s, xn, xe, xr):
        t1, l1 = s.topo(xn, xe); t2, l2 = s.chan(xr)
        if s.view == "topo": return t1, l1
        if s.view == "chan": return t2, l2
        return (t1 + t2) / 2, (l1 + l2) / 2

def norm_adj(A):
    Ah = A + np.eye(len(A)); Dm = np.diag(1 / np.sqrt(Ah.sum(1))); return (Dm @ Ah @ Dm).astype(np.float32)

def fit_predict(make, Xin, tr, te, seed, ep=60, bs=32, lr=2e-3):
    torch.manual_seed(seed); np.random.seed(seed); net = make()
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=ep * ((len(tr) + bs - 1) // bs))
    Xt = [torch.tensor(x) for x in Xin] if isinstance(Xin, (list, tuple)) else torch.tensor(Xin); Yt = torch.tensor(yt, dtype=torch.long); Yl = torch.tensor(yl, dtype=torch.long); rng = np.random.default_rng(seed)
    for e in range(ep):
        net.train(); o = rng.permutation(tr)
        for i in range(0, len(o), bs):
            b = o[i:i + bs]; lt, ll = net(*[x[b] for x in Xt]) if isinstance(Xt, list) else net(Xt[b]); loss = F.cross_entropy(lt, Yt[b]) + F.cross_entropy(ll, Yl[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad(): lt, ll = net(*[x[te] for x in Xt]) if isinstance(Xt, list) else net(Xt[te])
    return F.softmax(lt, 1).numpy(), F.softmax(ll, 1).numpy()

def raw_input(X, mask, folds_tr):
    keep = observed_channels(d, mask); Z = X[:, :, keep]
    sd = np.abs(Z[folds_tr]).max(1).mean(0) + 1e-6; return (Z / sd).astype(np.float32)

def node_input(X, mask, tr):
    NT = node_tensor(d, X)                                                    # N, n, 3, T
    keepv = mask.copy(); NT[:, ~keepv, 0] = 0                                 # voltage only at PMU buses
    obs = np.zeros((n, n), bool)                                              # flows only on branches touching a PMU bus
    NT2 = np.zeros_like(NT)
    for (f, t, k), j in d["pj"].items():
        if mask[d["bi"][f]] or mask[d["bi"][t]]:
            q = d["qj"][(f, t, k)]
            NT2[:, d["bi"][f], 1] += X[:, :, j]; NT2[:, d["bi"][t], 1] -= X[:, :, j]
            NT2[:, d["bi"][f], 2] += X[:, :, q]; NT2[:, d["bi"][t], 2] -= X[:, :, q]
    NT[:, :, 1:] = NT2[:, :, 1:]
    sc = np.abs(NT[tr]).max(-1).mean((0, 1)) + 1e-6; NT = NT / sc[None, None, :, None]
    flag = np.broadcast_to(mask[None, :, None, None].astype(np.float32), (len(X), n, 1, NT.shape[-1]))
    return np.concatenate([NT, flag], 2).astype(np.float32)

def edge_input(X, mask, tr):
    """Per-branch channels: voltage deviation at the from and to buses, active and reactive flow deviation. Voltages are
    zero at buses without a PMU; flows are zero for branches with no PMU at either end."""
    E = len(d["lines"]); out = np.zeros((len(X), E, 4, X.shape[1]), np.float32)
    for e, (f, t, k) in enumerate(d["lines"]):
        i, j = d["bi"][f], d["bi"][t]
        if mask[i]: out[:, e, 0] = X[:, :, d["vidx"][f]]
        if mask[j]: out[:, e, 1] = X[:, :, d["vidx"][t]]
        if mask[i] or mask[j]: out[:, e, 2] = X[:, :, d["pj"][(f, t, k)]]; out[:, e, 3] = X[:, :, d["qj"][(f, t, k)]]
    sc = np.abs(out[tr]).max(-1).mean((0, 1)) + 1e-6; return (out / sc[None, None, :, None]).astype(np.float32)

INC = np.zeros((n, len(d["lines"])), np.float32)
for e, (f, t, k) in enumerate(d["lines"]): INC[d["bi"][f], e] = INC[d["bi"][t], e] = 1
INC = INC / INC.sum(1, keepdims=True).clip(1)

def summary(Z):
    a = np.abs(Z); return np.c_[a.max(1), Z[:, -15:].mean(1), Z.min(1), Z.max(1), Z.std(1), a.argmax(1) / Z.shape[1]]

for sc in SCEN:
    X, mask, folds = scenario(sc)
    for m in MODELS:
        if m == "GRU" and sc != "full": continue   # slowest baseline; evaluated on the full-observability scenario only
        for seed in (SEEDS if m not in ("LGBM", "MiniRocket") else [0]):
            for k, (tr, te) in enumerate(folds):
                f = f"{OUT}/{sc}_{m}_s{seed}_f{k}.npz"
                if os.path.exists(f): continue
                t0 = time.time()
                if m == "LGBM":
                    Z = summary(raw_input(X, mask, tr)); pt, pl = [], []
                    for y, o in ((yt, pt), (yl, pl)):
                        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5, min_child_samples=5,
                                                 verbose=-1, n_jobs=2).fit(Z[tr], y[tr])
                        P = np.zeros((len(te), len(TYPES) if y is yt else n)); P[:, clf.classes_] = clf.predict_proba(Z[te]); o.append(P)
                    pt, pl = pt[0], pl[0]
                elif m == "GBDT-node":   # proposed branch C: gradient boosting on bus-level physical channels and raw channels
                    Zn = node_input(X, mask, tr); Nn = Zn.shape[0]
                    Zs = np.c_[summary(Zn[:, :, :3].reshape(Nn, -1, Zn.shape[-1]).transpose(0, 2, 1)), summary(raw_input(X, mask, tr))]; out = []
                    for y, K in ((yt, len(TYPES)), (yl, n)):
                        clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5, min_child_samples=5,
                                                 verbose=-1, n_jobs=2).fit(Zs[tr], y[tr])
                        P = np.zeros((len(te), K)); P[:, clf.classes_] = clf.predict_proba(Zs[te]); out.append(P)
                    pt, pl = out
                elif m == "MiniRocket":
                    from aeon.transformations.collection.convolution_based import MiniRocket
                    Z = raw_input(X, mask, tr).transpose(0, 2, 1).astype(np.float64)
                    mr = MiniRocket(random_state=0).fit(Z[tr]); Ztr, Zte = mr.transform(Z[tr]), mr.transform(Z[te])
                    mu, sdv = Ztr.mean(0), Ztr.std(0) + 1e-6; Ztr, Zte = (Ztr - mu) / sdv, (Zte - mu) / sdv; out = []
                    for y, K in ((yt, len(TYPES)), (yl, n)):
                        r = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(Ztr, y[tr]); s_ = r.decision_function(Zte)
                        P = np.full((len(te), K), -1e9); P[:, r.classes_] = s_; P = np.exp(P - P.max(1, keepdims=True)); out.append(P / P.sum(1, keepdims=True))
                    pt, pl = out
                elif m in ("CNN1D", "ResNet1D", "GRU", "TST"):
                    Z = raw_input(X, mask, tr); c = Z.shape[2]
                    make = {"CNN1D": lambda: CNN1D(c), "ResNet1D": lambda: ResNet1D(c), "GRU": lambda: GRU(c), "TST": lambda: TST(c, T=Z.shape[1])}[m]
                    pt, pl = fit_predict(make, Z, tr, te, seed)
                elif m.startswith("TOPOGRID"):
                    Zn = node_input(X, mask, tr); Ze = edge_input(X, mask, tr); Zr = raw_input(X, mask, tr); c = Zr.shape[2]
                    if m == "TOPOGRID-noflow": Zn = Zn.copy(); Zn[:, :, 1:3] = 0; Ze = Ze.copy(); Ze[:, :, 2:] = 0
                    Ah = norm_adj(np.zeros_like(A) if m == "TOPOGRID-nograph" else A)
                    view = {"TOPOGRID-topo": "topo", "TOPOGRID-chan": "chan"}.get(m, "both")
                    pt, pl = fit_predict(lambda: TOPOGRID(Ah, c, graph=(m != "TOPOGRID-nograph"), view=view, edges=(m != "TOPOGRID-noedge")), [Zn, Ze, Zr], tr, te, seed)
                elif m.startswith("TOPO"):
                    Z = node_input(X, mask, tr)
                    if m == "TOPO-noflow": Z = Z.copy(); Z[:, :, 1:3] = 0
                    Ah = norm_adj(np.zeros_like(A) if m == "TOPO-nograph" else A)
                    pt, pl = fit_predict(lambda: TOPO(Ah, graph=(m != "TOPO-nograph")), Z, tr, te, seed)
                np.savez(f, pt=pt.astype(np.float32), pl=pl.astype(np.float32), te=te, sec=time.time() - t0, mask=mask)
                print(f"{sc} {m} s{seed} f{k}: type acc {(pt.argmax(1)==yt[te]).mean():.3f} loc acc {(pl.argmax(1)==yl[te]).mean():.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
print("done")
