"""Neural baselines under the same outage protocol as 07_daily_outage.py.

Models (all trained on log1p(PM2.5), L1 loss, early-stopped on 2022, 3 seeds averaged):
  gru        - global GRU over a 14-day window of the station's own inputs + neighbour/network
               summaries (the same information as LightGBM 'net'), station embedding.
  gru_aug    - same, trained with simulated own-station outages (1, 3 or 7 days) on half the windows.
  ggru_aug   - graph GRU (DCRNN-style graph-convolutional GRU cell, in the spirit of graph-diffusion
               GRUs used for Bangladesh PM2.5), all stations jointly on the training-correlation
               graph from neighbours.json; own inputs only, neighbours enter through the graph.
               Trained with outage augmentation.

Evaluation rows are exactly the (station, target_day) rows of 07's test_predictions.parquet, so
persistence and LightGBM numbers are directly comparable. An outage of L days masks, for the
target station only: PM2.5 for the last L days, other pollutants for the last min(L, 2) days and
weather on the issue day (as in 07).

Usage: python scripts/10_neural_baselines.py --data data/camsbd_hourly.parquet \
          --daily results/daily --out results/neural
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aqibench import metrics  # noqa: E402
from aqibench.config import CFG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--daily", type=Path, required=True, help="output dir of 07 (neighbours, test predictions)")
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--n-boot", type=int, default=500)
ap.add_argument("--models", default="gru,gru_aug,ggru_aug")
ap.add_argument("--cal-split", default="2022-07-01", help="early-stop only on validation targets before this date (as in 07)")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)  # multi-threaded CPU GRU was ~50x slower here
W = 14
OWN_POLL = ["pm25", "pm10", "no2", "co", "o3", "so2"]
MET = ["temp", "rh", "ws", "rain", "pressure"]
OUTAGE_L = (1, 3, 7)

# ------------------------------------------------------------- daily cube (same rules as 07)
h = pd.read_parquet(a.data)
h["day"] = h["time"].dt.tz_convert(CFG.timezone).dt.tz_localize(None).dt.floor("D")
h.loc[h["time"].dt.hour == 0, "day"] -= pd.Timedelta(days=1)
cnt = h.groupby(["station", "day"])["pm25"].count()
daily = h.groupby(["station", "day"])[OWN_POLL + MET].mean()
daily.loc[cnt < 18, "pm25"] = np.nan
stations = sorted(daily.index.get_level_values(0).unique())
days = pd.date_range(daily.index.get_level_values(1).min(), daily.index.get_level_values(1).max(), freq="D")
N, T, V = len(stations), len(days), len(OWN_POLL) + len(MET)
X = np.full((T, N, V), np.nan, dtype=np.float32)
for j, s in enumerate(stations):
    X[:, j, :] = daily.loc[s].reindex(days)[OWN_POLL + MET].to_numpy()
day_idx = {d: i for i, d in enumerate(days)}
neigh = json.load(open(a.daily / "neighbours.json"))
sid = {s: i for i, s in enumerate(stations)}

tr_end, va_end = pd.Timestamp(CFG.train_end), pd.Timestamp(CFG.val_end)
tr_start = pd.Timestamp(CFG.train_start)
ti_train = np.where(days < tr_end)[0]
# log transform for non-negative pollutants, standardize with training statistics
Xl = X.copy()
for v in range(len(OWN_POLL)):
    Xl[..., v] = np.log1p(np.clip(Xl[..., v], 0, None))
mu = np.nanmean(Xl[ti_train].reshape(-1, V), axis=0)
sd = np.nanstd(Xl[ti_train].reshape(-1, V), axis=0) + 1e-6
Xn = (Xl - mu) / sd
M = (~np.isnan(Xn)).astype(np.float32)  # observation mask
Xn = np.nan_to_num(Xn, nan=0.0).astype(np.float32)
Y = Xl[..., 0]  # log1p pm25 (nan where missing)

# neighbour / network summaries of PM2.5 (standardized log scale), as 07 provides to LightGBM 'net'
pm = Xn[..., 0] * np.where(M[..., 0] > 0, 1, np.nan)
NB = np.zeros((T, N, 3), dtype=np.float32)
for j, s in enumerate(stations):
    nb = [sid[x] for x in neigh[s]]
    others = [k for k in range(N) if k != j]
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        NB[:, j, 0] = np.nan_to_num(np.nanmean(pm[:, nb], axis=1))
        NB[:, j, 1] = np.nan_to_num(np.nanmax(pm[:, nb], axis=1))
        NB[:, j, 2] = np.nan_to_num(np.nanmedian(pm[:, others], axis=1))
cal = np.stack([np.sin(2 * np.pi * days.dayofyear / 365.25), np.cos(2 * np.pi * days.dayofyear / 365.25),
                days.dayofweek / 6.0], axis=1).astype(np.float32)

# graph: symmetric correlation-neighbour graph, random-walk normalized (forward and backward = same)
A = np.zeros((N, N), dtype=np.float32)
for s, nb in neigh.items():
    if len(nb) <= 3:
        for x in nb:
            A[sid[s], sid[x]] = A[sid[x], sid[s]] = 1.0
A_hat = A / np.maximum(A.sum(1, keepdims=True), 1)
A_t = torch.tensor(A_hat)

# ------------------------------------------------------------- sample index
def split_of_issue(t):
    d, tgt = days[t], days[t] + pd.Timedelta(days=1)
    if d < tr_start + pd.Timedelta(days=W) or t + 1 >= T:
        return None
    if d < tr_end:
        return "train" if tgt < tr_end else None
    if d < va_end:
        return "val" if tgt < pd.Timestamp(a.cal_split) - pd.Timedelta(days=1) else None
    return "test"


issues = {"train": [], "val": [], "test": []}
for t in range(W - 1, T - 1):
    k = split_of_issue(t)
    if k:
        issues[k].append(t)
issues = {k: np.array(v) for k, v in issues.items()}
tp = pd.read_parquet(a.daily / "test_predictions.parquet")
seen = sorted(tp["station"].unique())
seen_idx = np.array([sid[s] for s in seen])
train_nodes = np.zeros(N, bool)
train_nodes[seen_idx] = True


def window(t, outage_node=None, L=0):
    """Inputs for issue day t: (W, N, F)."""
    sl = slice(t - W + 1, t + 1)
    x, m = Xn[sl].copy(), M[sl].copy()
    if outage_node is not None and L > 0:
        j = outage_node
        x[-L:, j, 0] = 0; m[-L:, j, 0] = 0
        x[-min(L, 2):, j, 1:len(OWN_POLL)] = 0; m[-min(L, 2):, j, 1:len(OWN_POLL)] = 0
        x[-1:, j, len(OWN_POLL):] = 0; m[-1:, j, len(OWN_POLL):] = 0
    c = np.broadcast_to(cal[sl][:, None, :], (W, N, 3))
    return x, m, c


class GRUModel(nn.Module):
    def __init__(self, f_in, n_st, hid=64, use_emb=True):
        super().__init__()
        self.use_emb = use_emb
        self.emb = nn.Embedding(n_st, 8)
        self.gru = nn.GRU(f_in + 8, hid, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid + 3, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, z, st, cal_t):  # z (B, W, F)
        e = self.emb(st)[:, None, :].expand(-1, z.shape[1], -1)
        if not self.use_emb:
            e = torch.zeros_like(e)
        _, hN = self.gru(torch.cat([z, e], -1))
        return self.head(torch.cat([hN[-1], cal_t], -1)).squeeze(-1)


class GCGRUCell(nn.Module):
    def __init__(self, f_in, hid, K=2):
        super().__init__()
        self.K, self.hid = K, hid
        self.g = nn.Linear((f_in + hid) * (K + 1), 2 * hid)
        self.c = nn.Linear((f_in + hid) * (K + 1), hid)

    def conv(self, z):  # z (B, N, D) -> (B, N, D*(K+1))
        out, cur = [z], z
        for _ in range(self.K):
            cur = torch.einsum("ij,bjd->bid", A_t, cur)
            out.append(cur)
        return torch.cat(out, -1)

    def forward(self, x, hs):
        r, u = torch.sigmoid(self.g(self.conv(torch.cat([x, hs], -1)))).chunk(2, -1)
        c = torch.tanh(self.c(self.conv(torch.cat([x, r * hs], -1))))
        return u * hs + (1 - u) * c


class GGRU(nn.Module):
    def __init__(self, f_in, n_st, hid=48, use_emb=True):
        super().__init__()
        self.use_emb = use_emb
        self.emb = nn.Parameter(torch.randn(n_st, 8) * 0.1)
        self.cell = GCGRUCell(f_in + 8, hid)
        self.head = nn.Sequential(nn.Linear(hid + 3, 32), nn.ReLU(), nn.Linear(32, 1))
        self.hid = hid

    def forward(self, z, cal_t):  # z (B, W, N, F); cal_t (B, 3)
        B, Wn, Nn, _ = z.shape
        hs = z.new_zeros(B, Nn, self.hid)
        e = self.emb[None].expand(B, -1, -1)
        if not self.use_emb:
            e = torch.zeros_like(e)
        for k in range(Wn):
            hs = self.cell(torch.cat([z[:, k], e], -1), hs)
        c = cal_t[:, None, :].expand(-1, Nn, -1)
        return self.head(torch.cat([hs, c], -1)).squeeze(-1)  # (B, N)


def feats_gru(x, m, c, j):
    nb = NB[:, j, :]
    return np.concatenate([x[:, j], m[:, j], c[:, j]], -1)


OFFS = np.arange(-W + 1, 1)
NP_ = len(OWN_POLL)


def _outage_masks(Ls):
    """Per-sample masks (B, W) for pm25, other pollutants and weather given outage lengths."""
    Ls = np.asarray(Ls)[:, None]
    k = np.arange(W)[None, :]
    return (k >= W - Ls), (k >= W - np.minimum(Ls, 2)) & (Ls > 0), (k >= W - 1) & (Ls > 0)


def _apply(x, m, Ls):
    mp, mo, mw = _outage_masks(Ls)
    keep = np.ones_like(m)
    keep[..., 0] *= ~mp
    keep[..., 1:NP_] *= ~mo[..., None]
    keep[..., NP_:] *= ~mw[..., None]
    return x * keep, m * keep


def build_gru_batch(ts, nodes, outage=None):
    ts, nodes = np.asarray(ts), np.asarray(nodes)
    tw = ts[:, None] + OFFS[None]
    x, m = Xn[tw, nodes[:, None]], M[tw, nodes[:, None]]  # (B, W, V)
    if outage is not None:
        x, m = _apply(x, m, outage)
    nb = NB[tw, nodes[:, None]]
    c = cal[tw]
    Z = np.concatenate([x, m, nb, c], -1).astype(np.float32)
    return (torch.from_numpy(Z), torch.from_numpy(nodes.astype(np.int64)), torch.from_numpy(cal[ts + 1]),
            Y[ts + 1, nodes].astype(np.float32))


def build_ggru_batch(ts, outage_nodes=None, Ls=None):
    ts = np.asarray(ts)
    tw = ts[:, None] + OFFS[None]
    x, m = Xn[tw].copy(), M[tw].copy()  # (B, W, N, V)
    if outage_nodes is not None:
        b = np.arange(len(ts))
        xs, ms = _apply(x[b, :, outage_nodes], m[b, :, outage_nodes], Ls)
        x[b, :, outage_nodes], m[b, :, outage_nodes] = xs, ms
    c = np.broadcast_to(cal[tw][:, :, None, :], (len(ts), W, N, 3))
    Z = np.concatenate([x, m, c], -1).astype(np.float32)
    return torch.from_numpy(Z), torch.from_numpy(cal[ts + 1]), Y[ts + 1].astype(np.float32)


def rand_outage(n, rng, aug):
    if not aug:
        return [0] * n
    return [int(rng.choice(OUTAGE_L)) if rng.random() < 0.5 else 0 for _ in range(n)]


def pairs(ts):
    P = [(t, j) for t in ts for j in seen_idx if not np.isnan(Y[t + 1, j])]
    return np.array(P)


def train_gru(seed, aug, use_emb=True):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    trp, vap = pairs(issues["train"]), pairs(issues["val"])
    f_in = 2 * V + 3 + 3
    mdl = GRUModel(f_in, N, use_emb=use_emb)
    opt = torch.optim.Adam(mdl.parameters(), 1e-3, weight_decay=1e-5)
    # fixed validation set (with the same augmentation, as 07 does for LightGBM)
    vo = rand_outage(len(vap), np.random.default_rng(seed + 99), aug)
    vb = build_gru_batch(vap[:, 0], vap[:, 1], vo)
    best, best_state, bad = 1e9, None, 0
    for ep in range(a.epochs):
        mdl.train()
        perm = rng.permutation(len(trp))
        for k in range(0, len(perm), 256):
            idx = perm[k:k + 256]
            z, st, c, y = build_gru_batch(trp[idx, 0], trp[idx, 1], rand_outage(len(idx), rng, aug))
            loss = (mdl(z, st, c) - torch.tensor(y)).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        mdl.eval()
        with torch.no_grad():
            vl = (mdl(*vb[:3]) - torch.tensor(vb[3])).abs().mean().item()
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in mdl.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    mdl.load_state_dict(best_state)
    return mdl, best, ep


def train_ggru(seed, aug=True, use_emb=True):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    f_in = 2 * V + 3
    mdl = GGRU(f_in, N, use_emb=use_emb)
    opt = torch.optim.Adam(mdl.parameters(), 1e-3, weight_decay=1e-5)
    trt, vat = issues["train"], issues["val"]

    def aug_nodes(n, r):
        # one random seen station per sample is put into an outage on half the samples
        nodes = r.choice(seen_idx, n)
        Ls = [int(r.choice(OUTAGE_L)) if r.random() < 0.5 else 0 for _ in range(n)]
        return nodes, Ls

    vr = np.random.default_rng(seed + 99)
    vn, vL = aug_nodes(len(vat), vr) if aug else (None, None)
    vb = build_ggru_batch(vat, vn, vL)
    vy = torch.tensor(vb[2]); vmask = ~torch.isnan(vy) & torch.tensor(train_nodes)[None]
    best, best_state, bad = 1e9, None, 0
    for ep in range(a.epochs):
        mdl.train()
        perm = rng.permutation(len(trt))
        for k in range(0, len(perm), 32):
            idx = trt[perm[k:k + 32]]
            nodes, Ls = aug_nodes(len(idx), rng) if aug else (None, None)
            z, c, y = build_ggru_batch(idx, nodes, Ls)
            y = torch.tensor(y); msk = ~torch.isnan(y) & torch.tensor(train_nodes)[None]
            if msk.sum() == 0:
                continue
            out = mdl(z, c)
            loss = (out[msk] - y[msk]).abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        mdl.eval()
        with torch.no_grad():
            out = mdl(vb[0], vb[1])
            vl = (out[vmask] - vy[vmask]).abs().mean().item()
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in mdl.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 8:
                break
    mdl.load_state_dict(best_state)
    return mdl, best, ep


# ------------------------------------------------------------- evaluation rows (identical to 07)
obs = tp[tp["scenario"] == "observed"].reset_index(drop=True)
obs_t = np.array([day_idx[pd.Timestamp(d) - pd.Timedelta(days=1)] for d in obs["target_day"]])
obs_j = np.array([sid[s] for s in obs["station"]])
nat = tp[tp["scenario"] == "natural_outage"].reset_index(drop=True)
nat_key = set(zip(nat["station"], pd.to_datetime(nat["target_day"])))
nat_mask = np.array([(s, pd.Timestamp(d)) in nat_key for s, d in zip(obs["station"], obs["target_day"])])


def predict(kind, mdl, L):
    mdl.eval()
    out = np.empty(len(obs), dtype=np.float32)
    with torch.no_grad():
        if kind == "gru":
            for k in range(0, len(obs), 1024):
                z, st, c, _ = build_gru_batch(obs_t[k:k + 1024], obs_j[k:k + 1024], [L] * len(obs_t[k:k + 1024]))
                out[k:k + 1024] = mdl(z, st, c).numpy()
        else:
            for k in range(0, len(obs), 256):
                ts, js = obs_t[k:k + 256], obs_j[k:k + 256]
                z, c, _ = build_ggru_batch(ts, js if L else None, [L] * len(ts) if L else None)
                o = mdl(z, c).numpy()
                out[k:k + 256] = o[np.arange(len(ts)), js]
    return np.expm1(out)


log = []
preds = {}
for name in a.models.split(","):
    kind = "ggru" if name.startswith("ggru") else "gru"
    aug = "_aug" in name
    use_emb = not name.endswith("_noid")
    P = {L: [] for L in (0, *OUTAGE_L)}
    for s in range(a.seeds):
        t0 = time.time()
        mdl, vl, ep = (train_ggru(CFG.seed + s, aug, use_emb) if kind == "ggru" else train_gru(CFG.seed + s, aug, use_emb))
        for L in P:
            P[L].append(predict(kind, mdl, L))
        log.append({"model": name, "seed": s, "val_l1_log": vl, "epochs": ep + 1, "sec": round(time.time() - t0)})
        print(log[-1], flush=True)
    preds[name] = {L: np.mean(v, axis=0) for L, v in P.items()}

# ------------------------------------------------------------- scoring with 07's references
rng = np.random.default_rng(CFG.seed)


def boot(df, y, p, ref, n=a.n_boot):
    d = pd.to_datetime(df["target_day"]).to_numpy()
    ud = np.unique(d)
    pos = {k: np.where(d == k)[0] for k in ud}
    vals = []
    for _ in range(n):
        idx = np.concatenate([pos[k] for k in rng.choice(ud, len(ud))])
        vals.append(metrics.skill(y[idx], p[idx], ref[idx]))
    return np.quantile(vals, [0.025, 0.975])


rows = []
scen = {"observed": 0, "outage_1d": 1, "outage_3d": 3, "outage_7d": 7}
for sc, L in scen.items():
    ref_df = tp[tp["scenario"] == sc].reset_index(drop=True)
    assert (ref_df["station"].to_numpy() == obs["station"].to_numpy()).all()
    y, pers = ref_df["y"].to_numpy(), ref_df["persistence"].to_numpy()
    cand = {"persistence": pers, "gbm_net_aug": ref_df["p"].to_numpy()}
    cand.update({k: v[L] for k, v in preds.items()})
    for k, p in cand.items():
        r = {"scenario": sc, "model": k, "n": len(y), "MAE": metrics.mae(y, p), "skill_vs_persistence": metrics.skill(y, p, pers)}
        r.update({f"{m}_legacy": v for m, v in metrics.exceedance_scores(y, p, "legacy_1999").items()})
        if k != "persistence" and a.n_boot:
            r["skill_ci_lo"], r["skill_ci_hi"] = boot(ref_df, y, p, pers)
        rows.append(r)
# natural outages: rows of 'observed' with days_since_obs >= 1 (inputs genuinely missing)
nd = obs[nat_mask].reset_index(drop=True)
y, pers = nd["y"].to_numpy(), nd["persistence"].to_numpy()
cand = {"persistence": pers, "gbm_net_aug": nd["p"].to_numpy()}
cand.update({k: v[0][nat_mask] for k, v in preds.items()})
for k, p in cand.items():
    r = {"scenario": "natural_outage", "model": k, "n": len(y), "MAE": metrics.mae(y, p), "skill_vs_persistence": metrics.skill(y, p, pers)}
    r.update({f"{m}_legacy": v for m, v in metrics.exceedance_scores(y, p, "legacy_1999").items()})
    if k != "persistence" and a.n_boot:
        r["skill_ci_lo"], r["skill_ci_hi"] = boot(nd, y, p, pers)
    rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(a.out / "neural_scenarios.csv", index=False)
pd.DataFrame(log).to_csv(a.out / "neural_training_log.csv", index=False)
out = obs[["station", "target_day", "y"]].copy()
for k, v in preds.items():
    for L, p in v.items():
        out[f"{k}_L{L}"] = p
out.to_parquet(a.out / "neural_test_predictions.parquet")
pd.set_option("display.width", 200)
print(res.pivot(index="model", columns="scenario", values="skill_vs_persistence").round(3).to_string())
print(res.pivot(index="model", columns="scenario", values="MAE").round(2).to_string())
print(res.pivot(index="model", columns="scenario", values="CSI_legacy").round(3).to_string() if "CSI_legacy" in res else res.columns)
