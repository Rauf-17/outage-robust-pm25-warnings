"""Conference figures from actual results (no simulated values).

  fig_availability : share of valid PM2.5 days per station and month (from the cleaned hourly file)
  fig_outage       : (a) skill vs outage length for LightGBM, GRU and graph GRU, with and without
                     outage augmentation / station identity; (b) interval coverage
  fig_category     : MAE by observed AQI category, data present vs 7-day outage
  fig_perfdiag     : performance diagram (POD vs success ratio, CSI isolines) for Unhealthy-or-worse

Usage: python scripts/13_figures.py --data data/camsbd_hourly.parquet --daily results/daily_v2 \
          --neural results/neural_v2 --out ../manuscript/conference/figs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--daily", type=Path, required=True)
ap.add_argument("--neural", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--lag14", type=Path, help="07 output with --max-lag 14 (LightGBM with a 14-day own window)")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
GREY, INK, INK2, GRID = "#8a8a8a", "#1f1f1f", "#5c5c5c", "#ececec"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
NICE = {"barc_dhaka": "BARC Dhaka", "barishal": "Barishal", "cda_agrabad": "CDA Agrabad", "cumilla": "Cumilla",
        "darussalam_dhaka": "Darussalam Dhaka", "doe_agargaon_dhaka": "DoE Agargaon*", "gazipur": "Gazipur",
        "khulna": "Khulna\u2020", "mymensingh": "Mymensingh", "narayanganj": "Narayanganj", "narsingdi": "Narsingdi\u2020",
        "rajshahi": "Rajshahi*", "rangpur": "Rangpur\u2020", "savar": "Savar", "sylhet": "Sylhet",
        "sangsad_dhaka": "Sangsad Dhaka", "tv_station_ctg": "TV Station Ctg"}


def save(fig, name):
    fig.savefig(a.out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(a.out / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- availability heatmap
h = pd.read_parquet(a.data, columns=["station", "time", "pm25"])
h["day"] = h["time"].dt.tz_convert("Asia/Dhaka").dt.tz_localize(None).dt.floor("D")
h.loc[h["time"].dt.hour == 0, "day"] -= pd.Timedelta(days=1)
cnt = h.groupby(["station", "day"])["pm25"].count()
valid = (cnt >= 18).rename("ok").reset_index()
valid = valid[(valid["day"] >= "2013-01-01") & (valid["day"] < "2025-01-01")]
valid["month"] = valid["day"].dt.to_period("M")
months = pd.period_range("2013-01", "2024-12", freq="M")
dim = months.days_in_month.to_numpy()
mat = valid.groupby(["station", "month"])["ok"].sum().unstack().reindex(columns=months).fillna(0)
mat = mat / dim[None, :]
mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).index]
cmap = LinearSegmentedColormap.from_list("seqblue", ["#f4f8fe", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(7.1, 2.55))
m = np.ma.masked_where(mat.to_numpy() == 0, mat.to_numpy())
cmap.set_bad("#e6e6e6")
im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(mat)), [NICE.get(s, s) for s in mat.index], fontsize=6.5)
yrs = [i for i, p in enumerate(months) if p.month == 1]
ax.set_xticks(yrs, [str(months[i].year) for i in yrs], fontsize=6.5)
for i, lab in ((months.get_loc(pd.Period("2022-01", "M")), "val."), (months.get_loc(pd.Period("2023-01", "M")), "test")):
    ax.axvline(i - 0.5, color=INK, lw=0.9)
    ax.text(i + 0.5, -0.9, lab, fontsize=6.2, color=INK, va="bottom")
ax.text(0.5, -0.9, "training", fontsize=6.5, color=INK, va="bottom")
for sp in ax.spines.values():
    sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
cb.set_label("Share of days with valid\n24-h PM$_{2.5}$ (\u226518 h)", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
cb.outline.set_visible(False)
ax.set_xlabel("Grey: no valid day in month.  *no training data (unseen-station test).  \u2020some 2013\u20132021 dates rebuilt by position.",
              fontsize=6.2, color=INK2)
save(fig, "fig_availability")

# ---------------------------------------------------------------- outage figure
r = pd.read_csv(a.daily / "daily_scenarios.csv")
nn = pd.concat([pd.read_csv(f) for f in sorted(a.neural.glob("*/neural_scenarios.csv"))])
nn = nn[~nn["model"].isin(["persistence", "gbm_net_aug"])]
if a.lag14:
    r14 = pd.read_csv(a.lag14 / "daily_scenarios.csv")
    r14 = r14[r14["model"].isin(["gbm_net_aug", "gbm_net_aug_nostation"])].assign(model=lambda d: d["model"] + "_14")
    r = pd.concat([r, r14])
allr = pd.concat([r[["scenario", "model", "skill_vs_persistence", "skill_ci_lo", "skill_ci_hi"]],
                  nn[["scenario", "model", "skill_vs_persistence", "skill_ci_lo", "skill_ci_hi"]]])
iv = pd.read_csv(a.daily / "daily_intervals.csv")
on = pd.read_csv(a.daily / "daily_online_intervals.csv")
sc, x = ["observed", "outage_1d", "outage_3d", "outage_7d"], np.array([0, 1, 3, 7])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.6))


def get(df, model, col="skill_vs_persistence"):
    q = df[df["model"] == model].set_index("scenario")
    return np.array([q.loc[s, col] if s in q.index else np.nan for s in sc]) * 100


series = [("gbm_own", ORANGE, "-", "LightGBM own"), ("gbm_net", YELLOW, "-", "LightGBM net"),
          ("gbm_net_aug", BLUE, "-", "LightGBM net+aug"), ("gbm_net_aug_nostation", BLUE, ":", "LightGBM net+aug, no ID"),
          ("gbm_net_aug_nostation_14", GREEN, ":", "LightGBM-14 net+aug, no ID"),
          ("gru_aug", AQUA, "-", "GRU+aug"), ("gru_aug_noid", AQUA, ":", "GRU+aug, no ID"),
          ("ggru_aug", MAGENTA, "-", "Graph GRU+aug")]
BAND = {"gbm_net_aug", "gru_aug"}
for k, c, ls, lab in series:
    y = get(allr, k)
    if np.all(np.isnan(y)):
        continue
    lo, hi = get(allr, k, "skill_ci_lo"), get(allr, k, "skill_ci_hi")
    if k in BAND:
        a1.fill_between(x, lo, hi, color=c, alpha=0.12, lw=0)
    a1.plot(x, y, color=c, ls=ls, lw=1.6, marker="o", ms=3.4, mec="white", mew=0.7, label=lab)
a1.axhline(0, color=GREY, lw=1, ls="--")
a1.text(0.1, 0.6, "persistence", color=INK2, fontsize=6.5, va="bottom")
a1.set_ylabel("MAE skill vs persistence (%)")
a1.set_title("(a) Forecast skill (bands: 95% CI)", loc="left", fontsize=8, color=INK)
a1.set_xticks(x, ["none", "1 d", "3 d", "7 d"])
a1.set_xlabel("Own-station outage at issue time")
a1.grid(axis="y", color=GRID, lw=0.6)
fig.legend(*a1.get_legend_handles_labels(), fontsize=6, frameon=False, loc="lower center", ncol=4,
           handlelength=2.2, bbox_to_anchor=(0.45, -0.1))


def cov(df, meth):
    return [100 * df.query("scenario==@s and method==@meth and category=='All'").coverage.iloc[0] for s in sc]


for ys, c, lab in ((cov(iv, "pooled"), ORANGE, "Pooled, static"), (cov(iv, "outage_x_category"), YELLOW, "Outage bin, static"),
                   (cov(on, "aci_bin"), BLUE, "Outage bin, online")):
    a2.plot(x, ys, color=c, lw=1.6, marker="o", ms=3.4, mec="white", mew=0.7)
    a2.annotate(lab, (7, ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", color=INK, fontsize=6.5)
a2.axhline(90, color=GREY, lw=1, ls="--")
a2.text(0.1, 90.3, "nominal 90%", color=INK2, fontsize=6.5, va="bottom")
a2.set_ylabel("Interval coverage (%)")
a2.set_title("(b) Coverage of 90% intervals", loc="left", fontsize=8, color=INK)
a2.set_xticks(x, ["none", "1 d", "3 d", "7 d"])
a2.set_xlabel("Own-station outage at issue time")
a2.set_xlim(-0.4, 7.4)
a2.grid(axis="y", color=GRID, lw=0.6)
fig.subplots_adjust(wspace=0.55, right=0.86, bottom=0.25)
save(fig, "fig_outage")

# ---------------------------------------------------------------- per-category MAE
pc = pd.read_csv(a.daily / "daily_per_category.csv")
pc = pc[pc["scheme"] == "legacy_1999"]
cats = ["Good", "Moderate", "Caution", "Unhealthy", "Very Unhealthy", "Extremely Unhealthy"]
mods = [("persistence", GREY, "o", "Persistence"), ("seasonal_naive_7d", YELLOW, "D", "Seasonal naive (7 d)"),
        ("scaled_neighbour", ORANGE, "s", "Scaled neighbour"), ("gbm_net_aug", BLUE, "o", "LightGBM net+aug")]
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.3), sharey=True)
for ax, scn, ttl in zip(axs, ("observed", "outage_7d"), ("(a) Own data present", "(b) 7-day own outage")):
    q = pc[pc["scenario"] == scn]
    for i, (k, c, mk, lab) in enumerate(mods):
        z = q[q["model"] == k].set_index("category").reindex(cats)
        ax.scatter(z["MAE"], np.arange(len(cats)) + (i - 1.5) * 0.15, color=c, marker=mk, s=16,
                   edgecolor="white", linewidth=0.6, zorder=3, label=lab)
    n = q[q["model"] == "persistence"].set_index("category").reindex(cats)["n"]
    ax.set_yticks(range(len(cats)), [f"{c} (n={int(v):,})" for c, v in zip(cats, n)], fontsize=6.5)
    ax.set_title(ttl, loc="left", fontsize=8, color=INK)
    ax.set_xlabel("MAE (\u00b5g m$^{-3}$) by observed category of the target day")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.invert_yaxis()
axs[1].legend(fontsize=6, frameon=False, loc="lower right")
fig.subplots_adjust(wspace=0.08)
save(fig, "fig_category")

# ---------------------------------------------------------------- performance diagram
fig, ax = plt.subplots(figsize=(3.45, 3.0))
sr = np.linspace(0.01, 1, 200)
for csi in (0.5, 0.6, 0.7, 0.8, 0.9):
    pod = 1 / (1 / csi - 1 / sr + 1)
    ok = (pod > 0) & (pod <= 1)
    ax.plot(sr[ok], pod[ok], color="#d9d9d9", lw=0.7)
    j = np.argmin(np.abs(pod - 0.55)) if csi < 0.6 else np.where(ok)[0][-1] if False else None
    yl = 1 / (1 / csi - 1 / 0.945 + 1)
    if 0.7 < yl < 0.95:
        ax.text(0.945, yl, f"CSI {csi:.1f}", fontsize=5.5, color=INK2, ha="right", va="bottom")
pts = [("persistence", GREY, "Persistence"), ("gbm_net_aug", BLUE, "LightGBM net+aug"),
       ("gbm_net_aug_nostation", "#84b9f3", "LightGBM net+aug, no ID"), ("gru_aug", AQUA, "GRU+aug"), ("ggru_aug", MAGENTA, "Graph GRU+aug")]
allx = pd.concat([r, nn.rename(columns={"POD_legacy": "POD_legacy_1999", "FAR_legacy": "FAR_legacy_1999"})])
for k, c, lab in pts:
    q = allx[allx["model"] == k].set_index("scenario")
    if "observed" not in q.index:
        continue
    for s, mk in (("observed", "o"), ("outage_7d", "^")):
        if s in q.index:
            ax.scatter(1 - q.loc[s, "FAR_legacy_1999"], q.loc[s, "POD_legacy_1999"], color=c, marker=mk, s=26,
                       edgecolor="white", linewidth=0.7, zorder=3, label=lab if s == "observed" else None)
    if "outage_7d" in q.index:
        ax.annotate("", (1 - q.loc["outage_7d", "FAR_legacy_1999"], q.loc["outage_7d", "POD_legacy_1999"]),
                    (1 - q.loc["observed", "FAR_legacy_1999"], q.loc["observed", "POD_legacy_1999"]),
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8, alpha=0.6))
ax.set_xlim(0.7, 0.95); ax.set_ylim(0.7, 0.95)
ax.set_xlabel("Success ratio (1 \u2212 FAR)")
ax.set_ylabel("Probability of detection")
ax.set_title("Unhealthy-or-worse warnings\n\u25cf own data present   \u25b2 7-day own outage", loc="left", fontsize=7.5, color=INK)
ax.legend(fontsize=5.8, frameon=False, loc="lower left")
save(fig, "fig_perfdiag")
print("figures written to", a.out)
