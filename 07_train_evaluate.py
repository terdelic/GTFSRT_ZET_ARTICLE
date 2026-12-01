"""
07_train_evaluate.py -- training of the models and comparison with the existing methods.

COMPARED METHODS
  M0   Timetable:          scheduled arrival - now (static GTFS)
  M1   ZET feed:           scheduled arrival + current delay from GTFS-RT
                           (the information that passengers currently receive)
  M1b  Scheduled travel time from the ACTUAL vehicle position to the stop
  M2   Application:        trimmed mean (P20-P80) of the historical travel times
                           for the key (route, direction, vehicle segment, target stop)
  M3   M2 + time window:   only the history within +-30 / +-10 min of the same time
                           of day (evaluated on a random test subset, as it is slow)
  LightGBM, XGBoost        gradient boosted decision trees
  MLP                      multilayer perceptron (scikit-learn), optional (RUN_MLP)
  + quantile LightGBM and conformalized quantile regression (CQR) -> 80 % prediction interval

  Training: days of the "train" set; early stopping and calibration: "val" (15 Jan 2026);
  ALL reported metrics are computed on the test day (16 Jan 2026), never seen by the models.

INPUT   work/05_dataset.parquet, work/05_pool.parquet
OUTPUT  results/tables/R4_*.(csv|tex) ... R11_*.(csv|tex), results/figures/R5_* ... R8_*
        work/07_test_predictions.parquet, work/07_lightgbm_model.txt
RUNTIME  depends on the computer: ~20-60 min (LightGBM/XGBoost and the ablation take the longest).
         For a quick test run, set RUN_ABLATION = False and RUN_XGBOOST = False in config.py.
"""
# %% 0) Settings and imports ---------------------------------------------------
import os
import sys
import time
from pathlib import Path

try:                                    # when run as a script
    ROOT = Path(__file__).resolve().parent
except NameError:                       # when run as a cell in the VS Code interactive window
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import config as C
import common as U

U.ensure_dirs()
N_THREADS = os.cpu_count() if C.N_JOBS == -1 else C.N_JOBS
rng = np.random.default_rng(C.RANDOM_SEED)

# Model features. 'dow' (day of week) is intentionally NOT included: the test day
# is a Friday, and there is no Friday in the training set.
FEATURES = [
    # static / position
    "route_code", "direction_id", "is_tram", "n_ahead", "target_k",
    "dist_to_stop_m", "along_m", "progress", "sched_remaining_s", "sched_tt_prev_s",
    # real-time (current vehicle)
    "gps_delay_s", "feed_delay_s", "since_prev_s", "speed_60s_ms",
    # leading vehicle
    "leader_age_s", "leader_delay_s", "leader_tt_s", "leader_ratio", "leader_est_s",
    # history (historical estimator of the application)
    "hist_tm", "hist_n",
    # time
    "tod_sin", "tod_cos", "tod_h", "holiday",
]
CATEGORICAL = ["route_code"]
GROUPS = {   # feature groups for the ablation study
    "real-time (current vehicle)": ["gps_delay_s", "feed_delay_s", "since_prev_s", "speed_60s_ms"],
    "leading vehicle": ["leader_age_s", "leader_delay_s", "leader_tt_s", "leader_ratio", "leader_est_s"],
    "historical (M2)": ["hist_tm", "hist_n"],
}
MODEL_NAMES = {   # names used in the tables and figures
    "m0": "M0 Timetable", "m1": "M1 GTFS-RT feed", "m1b": "M1b Scheduled run time",
    "m2": "M2 Historical trimmed mean", "lgb": "LightGBM", "xgb": "XGBoost", "mlp": "MLP",
}
timing = []   # (model, training time [s])

# %% 1) Loading and split -----------------------------------------------------
cols = FEATURES + ["y", "split", "mode", "tripKey", "t", "tod_s", "key", "m0", "m1", "m1b", "m2"]
ds = U.load_work("05_dataset", columns=cols)
train = ds[ds.split == "train"]
if C.MAX_TRAIN_ROWS and len(train) > C.MAX_TRAIN_ROWS:
    train = train.sample(C.MAX_TRAIN_ROWS, random_state=C.RANDOM_SEED)
val = ds[ds.split == "val"]
test = ds[ds.split == "test"].reset_index(drop=True)
del ds
U.log(f"Train: {len(train):,}  Val: {len(val):,}  Test: {len(test):,}")

pred = test[["tripKey", "t", "mode", "y", "tod_s", "m0", "m1", "m1b", "m2"]].copy()
pred["hbin"] = U.horizon_bin(pred.y)

# %% 2) LightGBM --------------------------------------------------------------
U.log("Training LightGBM ...")
params = dict(C.LGB_PARAMS, num_threads=N_THREADS, seed=C.RANDOM_SEED)


def fit_lgb(feats, params_, max_rounds, label=""):
    """Train LightGBM with early stopping on the validation day."""
    cat = [c for c in CATEGORICAL if c in feats]
    dtr = lgb.Dataset(train[feats], train.y, categorical_feature=cat, free_raw_data=False)
    dva = lgb.Dataset(val[feats], val.y, reference=dtr, categorical_feature=cat)
    t0 = time.time()
    model = lgb.train(params_, dtr, num_boost_round=max_rounds, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(C.LGB_EARLY_STOP, verbose=False),
                                 lgb.log_evaluation(200)])
    U.log(f"  {label}: {model.best_iteration} trees, {time.time() - t0:.0f} s")
    return model, time.time() - t0


lgb_model, sec = fit_lgb(FEATURES, params, C.LGB_MAX_ROUNDS, "LightGBM")
timing.append(("lgb", sec))
pred["lgb"] = lgb_model.predict(test[FEATURES], num_iteration=lgb_model.best_iteration)
lgb_model.save_model(str(C.WORK_DIR / "07_lightgbm_model.txt"))
U.log(f"LightGBM test MAE = {np.mean(np.abs(pred.lgb - pred.y)):.1f} s")

# %% 3) XGBoost ---------------------------------------------------------------
if C.RUN_XGBOOST:
    import xgboost as xgb
    U.log("Training XGBoost ...")

    def to_xgb(df):
        x = df[FEATURES].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=range(int(train[c].max()) + 1))
        return x

    dtr = xgb.QuantileDMatrix(to_xgb(train), train.y, enable_categorical=True)
    dva = xgb.DMatrix(to_xgb(val), val.y, enable_categorical=True)
    t0 = time.time()
    xgb_model = xgb.train(dict(C.XGB_PARAMS, nthread=N_THREADS, seed=C.RANDOM_SEED),
                          dtr, num_boost_round=C.XGB_MAX_ROUNDS, evals=[(dva, "val")],
                          early_stopping_rounds=C.XGB_EARLY_STOP, verbose_eval=200)
    timing.append(("xgb", time.time() - t0))
    dte = xgb.DMatrix(to_xgb(test), enable_categorical=True)
    pred["xgb"] = xgb_model.predict(dte, iteration_range=(0, xgb_model.best_iteration + 1))
    U.log(f"XGBoost: {xgb_model.best_iteration + 1} trees, test MAE = "
          f"{np.mean(np.abs(pred.xgb - pred.y)):.1f} s")
    del dtr, dva

# %% 4) Neural network (MLP, optional) -----------------------------------------
# Missing values are imputed, the features are scaled, and the route is one-hot
# encoded. The MLP is trained on a smaller sample (MLP_TRAIN_ROWS).
if C.RUN_MLP:
    from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    U.log("Training MLP ...")
    num = [f for f in FEATURES if f not in CATEGORICAL]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    mlp = TransformedTargetRegressor(
        regressor=Pipeline([("prep", prep),
                            ("mlp", MLPRegressor(hidden_layer_sizes=C.MLP_HIDDEN, batch_size=512,
                                                 learning_rate_init=1e-3, max_iter=C.MLP_MAX_ITER,
                                                 early_stopping=True, n_iter_no_change=8,
                                                 random_state=C.RANDOM_SEED))]),
        transformer=StandardScaler())
    sub = train.sample(min(C.MLP_TRAIN_ROWS, len(train)), random_state=C.RANDOM_SEED)
    t0 = time.time()
    mlp.fit(sub[FEATURES], sub.y)
    timing.append(("mlp", time.time() - t0))
    pred["mlp"] = mlp.predict(test[FEATURES])
    U.log(f"MLP: {mlp.regressor_.named_steps['mlp'].n_iter_} epochs, test MAE = "
          f"{np.mean(np.abs(pred.mlp - pred.y)):.1f} s")

MODELS = [m for m in ["m0", "m1", "m1b", "m2", "lgb", "xgb", "mlp"] if m in pred]

# %% 5) Table R4: overall accuracy on the test day ----------------------------
rows = []
for mname in MODELS:
    r = U.metrics(pred.y, pred[mname])
    rows.append({"Model": MODEL_NAMES[mname], **r})
r4 = pd.DataFrame(rows).set_index("Model")
best = r4.loc["LightGBM", "MAE"]
r4["MAE vs LightGBM (%)"] = 100 * (r4.MAE / best - 1)
print(r4.round(1).to_string())
U.save_table(r4.rename(columns={"MAE": "MAE (s)", "RMSE": "RMSE (s)", "MedAE": "MedAE (s)",
                                "Bias": "Bias (s)", "Within60s_%": "|e|<=60 s (%)",
                                "MAPE_%": "MAPE (%)"}),
             "R4_overall_accuracy",
             caption=("Accuracy of arrival time predictions on the test day (16 January 2026). "
                      "MAPE is computed for arrivals more than 2 min ahead."),
             label="tab:overall", decimals=1)

# %% 6) Table R5: MAE by horizon and transport mode ---------------------------
mae = lambda g, c: np.mean(np.abs(g[c] - g.y))
rows = []
for (mode, hb), g in pred.groupby(["mode", "hbin"], observed=True):
    rows.append({"Mode": mode, "Horizon (min)": hb, "N": len(g),
                 **{MODEL_NAMES[mn]: mae(g, mn) for mn in MODELS}})
for mode, g in pred.groupby("mode"):
    rows.append({"Mode": mode, "Horizon (min)": "All", "N": len(g),
                 **{MODEL_NAMES[mn]: mae(g, mn) for mn in MODELS}})
r5 = pd.DataFrame(rows).sort_values("Mode", kind="stable")
print(r5.round(1).to_string(index=False))
U.save_table(r5, "R5_mae_by_horizon_mode",
             caption="Mean absolute error (s) by prediction horizon and transport mode on the test day.",
             label="tab:horizon", decimals=1, index=False)

# %% 7) Figures: MAE by horizon and by hour -----------------------------------
STYLE = {"m0": ("#bdbdbd", ":"), "m1": ("#c0504d", "-"), "m1b": ("#9e9e9e", "--"),
         "m2": ("#f79646", "-"), "lgb": ("#1f4e79", "-"), "xgb": ("#4f81bd", "--"),
         "mlp": ("#8064a2", "-.")}
pred["hmin"] = np.floor(pred.y / 60)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, mode in zip(axes, ["tram", "bus"]):
    g = pred[(pred["mode"] == mode) & (pred.y < 30 * 60)]
    for mn in MODELS:
        e = (g[mn] - g.y).abs().groupby(g.hmin).mean()
        ax.plot(e.index + 0.5, e.values, color=STYLE[mn][0], ls=STYLE[mn][1], lw=1.6,
                label=MODEL_NAMES[mn])
    ax.set_title("Tram" if mode == "tram" else "Bus")
    ax.set_xlabel("Actual time to arrival (min)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("MAE (s)")
fig.tight_layout()
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8, frameon=False)
U.save_figure(fig, "R5_mae_vs_horizon")

pred["hour"] = (pred.tod_s // 3600).astype(int)
fig, ax = plt.subplots(figsize=(8, 3.6))
for mn in MODELS:
    e = (pred[mn] - pred.y).abs().groupby(pred.hour).mean()
    n = pred.groupby("hour").size()
    e = e[n >= 1000]                                 # hours with too few samples are not shown
    ax.plot(e.index, e.values, marker="o", ms=3, color=STYLE[mn][0], ls=STYLE[mn][1], label=MODEL_NAMES[mn])
ax.set_xlabel("Hour of day")
ax.set_ylabel("MAE (s)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, ncol=2)
U.save_figure(fig, "R5_mae_by_hour")

fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
for ax, mn in zip(axes, ["m1", "lgb"]):
    hb = ax.hexbin(pred.y / 60, pred[mn] / 60, gridsize=60, bins="log", cmap="Blues",
                   extent=(0, 40, 0, 40), mincnt=1)
    ax.plot([0, 40], [0, 40], "r-", lw=0.8)
    ax.set_title(MODEL_NAMES[mn])
    ax.set_xlabel("Actual time to arrival (min)")
axes[0].set_ylabel("Predicted time to arrival (min)")
fig.colorbar(hb, ax=axes, label="Samples (log)")
fig.savefig(C.FIGURES_DIR / "R5_predicted_vs_actual.png", dpi=200, bbox_inches="tight")
fig.savefig(C.FIGURES_DIR / "R5_predicted_vs_actual.pdf", bbox_inches="tight")
U.log("Figure saved: results/figures/R5_predicted_vs_actual.png / .pdf")

# %% 8) M3: history within a time-of-day window (test subset) ------------------
# For each query, the historical records with the SAME key and a time of day within
# +-W min are used. The history is sorted by (key, time of day), so the range is
# found by binary search.
U.log("Computing M3 (time window) ...")
pool = U.load_work("05_pool", columns=["key", "tod_s", "y"])
pool = pool.sort_values(["key", "tod_s"])
comb = pool.key.to_numpy() * 100_000 + pool.tod_s.to_numpy()     # tod < 86 400 < 100 000
ys = pool.y.to_numpy()
del pool

n_sub = min(C.M3_EVAL_ROWS, len(test))
sub_idx = np.sort(rng.choice(len(test), n_sub, replace=False))
q_key = test.key.to_numpy()[sub_idx]
q_tod = test.tod_s.to_numpy()[sub_idx]
m3 = pd.DataFrame(index=sub_idx)
for W in C.TIME_WINDOWS_MIN:
    lo = np.searchsorted(comb, q_key * 100_000 + np.maximum(q_tod - W * 60, 0), side="left")
    hi = np.searchsorted(comb, q_key * 100_000 + q_tod + W * 60, side="right")
    tm = np.full(n_sub, np.nan)
    for i in range(n_sub):
        if hi[i] > lo[i]:
            tm[i] = U.trimmed_mean(ys[lo[i]:hi[i]])     # same trimmed mean as M2
    m3[f"m3_{W}"] = np.where(np.isnan(tm), pred.m1b.to_numpy()[sub_idx], tm)   # no history -> M1b
    m3[f"n_{W}"] = hi - lo
# For comparison: number of records available to M2 without the time window
lo = np.searchsorted(comb, q_key * 100_000, side="left")
hi = np.searchsorted(comb, q_key * 100_000 + 99_999, side="right")
m3["n_all"] = hi - lo

ps = pred.loc[sub_idx]
rows = []
for name, yhat, n in [("M2 Historical trimmed mean (all day)", ps.m2, m3.n_all)] + \
        [(f"M3 Historical, +-{W} min window", m3[f"m3_{W}"], m3[f"n_{W}"]) for W in C.TIME_WINDOWS_MIN] + \
        [("LightGBM", ps.lgb, None)]:
    r = U.metrics(ps.y, yhat)
    rows.append({"Method": name, "MAE (s)": r["MAE"], "RMSE (s)": r["RMSE"], "Bias (s)": r["Bias"],
                 "Queries with >=5 records (%)": np.nan if n is None else U.pct(n >= 5),
                 "Median records per query": np.nan if n is None else float(np.median(n))})
r6 = pd.DataFrame(rows).set_index("Method")
print(r6.round(1).to_string())
U.save_table(r6, "R6_time_window_methods",
             caption=(f"Historical methods with and without a time-of-day window, evaluated on a random "
                      f"subset of {n_sub:,} test samples."),
             label="tab:timewindow", decimals=1)
del comb, ys

# %% 9) Statistical significance (Wilcoxon test on the trip level) -------------
# The samples of the same trip are not independent, so the MAE is first computed
# per trip, and the pairs (LightGBM vs. other method) are compared with the
# Wilcoxon signed-rank test.
abs_err = pred[MODELS].sub(pred.y, axis=0).abs()
trip_mae = abs_err.groupby(pred.tripKey).mean()
rows = []
for mn in MODELS:
    if mn == "lgb":
        continue
    diff = trip_mae[mn] - trip_mae["lgb"]
    stat, p = wilcoxon(trip_mae[mn], trip_mae["lgb"])
    rows.append({"Compared model": MODEL_NAMES[mn], "Trips": len(diff),
                 "Median trip MAE difference (s)": diff.median(),
                 "Trips where LightGBM is better (%)": U.pct(diff > 0),
                 "p-value": p})
r9 = pd.DataFrame(rows).set_index("Compared model")
print(r9.to_string())
r9_tex = r9.copy()
r9_tex["p-value"] = r9_tex["p-value"].map(lambda p: "<0.001" if p < 0.001 else f"{p:.3f}")
U.save_table(r9_tex, "R9_significance",
             caption="Wilcoxon signed-rank test of trip-level MAE: LightGBM versus the other methods (test day).",
             label="tab:wilcoxon", decimals=1)

# %% 10) Prediction intervals: quantile LightGBM + conformal calibration (CQR) --
# Two additional models predict the 10th and 90th percentile of the time to arrival.
# On the validation day, the nonconformity of the interval is measured, and the
# interval is widened so that it covers 80 % (CQR, Romano et al. 2019). The
# calibration is performed separately for each class of the PREDICTED horizon
# (the actual horizon is not known at prediction time).
U.log("Training the quantile models ...")
a = C.INTERVAL_ALPHA
qmodels = {}
for qq in (a / 2, 1 - a / 2):
    pq = dict(params, objective="quantile", alpha=qq, metric="quantile")
    qmodels[qq], sec = fit_lgb(FEATURES, pq, C.QUANTILE_MAX_ROUNDS, f"quantile {qq:.2f}")
    timing.append((f"lgb_q{qq:.2f}", sec))
lo_v = qmodels[a / 2].predict(val[FEATURES]);  hi_v = qmodels[1 - a / 2].predict(val[FEATURES])
lo_t = qmodels[a / 2].predict(test[FEATURES]); hi_t = qmodels[1 - a / 2].predict(test[FEATURES])
lo_v, hi_v = np.minimum(lo_v, hi_v), np.maximum(lo_v, hi_v)
lo_t, hi_t = np.minimum(lo_t, hi_t), np.maximum(lo_t, hi_t)
pbin_v = U.horizon_bin(np.clip(lgb_model.predict(val[FEATURES], num_iteration=lgb_model.best_iteration), 0, 3600))
pbin_t = U.horizon_bin(np.clip(pred.lgb, 0, 3600))
score = np.maximum(lo_v - val.y.to_numpy(), val.y.to_numpy() - hi_v)    # nonconformity score
Q = {}
for b in C.HORIZON_LABELS:
    s_b = np.sort(score[np.asarray(pbin_v == b)])
    k = int(np.ceil((len(s_b) + 1) * (1 - a))) - 1
    Q[b] = s_b[min(k, len(s_b) - 1)] if len(s_b) else 0.0
qt = pd.Series(pbin_t).astype(str).map(Q).to_numpy().astype(float)
pred["pi_lo_raw"], pred["pi_hi_raw"] = lo_t, hi_t
pred["pi_lo"], pred["pi_hi"] = np.maximum(lo_t - qt, 0), hi_t + qt

rows = []
for hb, g in list(pred.groupby("hbin", observed=True)) + [("All", pred)]:
    rows.append({"Horizon (min)": hb, "N": len(g),
                 "Coverage raw (%)": U.pct((g.y >= g.pi_lo_raw) & (g.y <= g.pi_hi_raw)),
                 "Width raw (s)": (g.pi_hi_raw - g.pi_lo_raw).mean(),
                 "Coverage CQR (%)": U.pct((g.y >= g.pi_lo) & (g.y <= g.pi_hi)),
                 "Width CQR (s)": (g.pi_hi - g.pi_lo).mean()})
r7 = pd.DataFrame(rows)
print(r7.round(1).to_string(index=False))
U.save_table(r7, "R7_prediction_intervals",
             caption=(f"Empirical coverage and mean width of {int(100 * (1 - a))}\\% prediction intervals on the "
                      "test day: quantile LightGBM before (raw) and after conformal calibration (CQR)."),
             label="tab:intervals", decimals=1, index=False)

fig, ax = plt.subplots(figsize=(6.5, 3.6))
x = np.arange(len(r7) - 1)
ax.bar(x - 0.2, r7["Coverage raw (%)"][:-1], width=0.4, color="#9e9e9e", label="Quantile LightGBM (raw)")
ax.bar(x + 0.2, r7["Coverage CQR (%)"][:-1], width=0.4, color="#1f4e79", label="After CQR calibration")
ax.axhline(100 * (1 - a), color="r", ls="--", lw=1, label="Target coverage")
ax.set_xticks(x, r7["Horizon (min)"][:-1])
ax.set_xlabel("Actual time to arrival (min)")
ax.set_ylabel("Coverage (%)")
ax.set_ylim(50, 100)
ax.legend(fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
U.save_figure(fig, "R7_interval_coverage")

# %% 11) Feature importance (SHAP values of LightGBM) --------------------------
# pred_contrib=True returns the TreeSHAP contribution of each feature for each row.
U.log("Computing SHAP values ...")
shap_rows = test.sample(min(C.SHAP_ROWS, len(test)), random_state=C.RANDOM_SEED)
contrib = lgb_model.predict(shap_rows[FEATURES], pred_contrib=True,
                            num_iteration=lgb_model.best_iteration)[:, :-1]
imp = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES).sort_values(ascending=False)
grp = {f: g for g, fs in GROUPS.items() for f in fs}
r8 = pd.DataFrame({"Feature": imp.index, "Group": [grp.get(f, "static / time") for f in imp.index],
                   "Mean |SHAP| (s)": imp.values})
print(r8.round(1).to_string(index=False))
U.save_table(r8, "R8_feature_importance",
             caption="Mean absolute SHAP contribution of the LightGBM features (test day sample).",
             label="tab:shap", decimals=1, index=False)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
top = r8.head(15)[::-1]
colors = {"real-time (current vehicle)": "#c0504d", "leading vehicle": "#9bbb59",
          "historical (M2)": "#f79646", "static / time": "#4f81bd"}
ax.barh(top.Feature, top["Mean |SHAP| (s)"], color=[colors[g] for g in top.Group])
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=g) for g, c in colors.items()], fontsize=8, loc="lower right")
ax.set_xlabel("Mean |SHAP value| (s)")
U.save_figure(fig, "R8_feature_importance")

# %% 12) Ablation: LightGBM without individual feature groups -----------------
if C.RUN_ABLATION:
    rows = [{"Feature set": "All features",
             **{f"MAE {hb}": mae(g, "lgb") for hb, g in pred.groupby("hbin", observed=True)},
             "MAE all": mae(pred, "lgb")}]
    for gname, gfeats in GROUPS.items():
        feats = [f for f in FEATURES if f not in gfeats]
        mdl, sec = fit_lgb(feats, params, C.LGB_MAX_ROUNDS, f"without: {gname}")
        p_ = mdl.predict(test[feats], num_iteration=mdl.best_iteration)
        tmp = pred[["y", "hbin"]].assign(p=p_)
        rows.append({"Feature set": f"Without {gname}",
                     **{f"MAE {hb}": np.mean(np.abs(g.p - g.y)) for hb, g in tmp.groupby("hbin", observed=True)},
                     "MAE all": np.mean(np.abs(tmp.p - tmp.y))})
    r10 = pd.DataFrame(rows).set_index("Feature set")
    print(r10.round(1).to_string())
    U.save_table(r10, "R10_ablation",
                 caption="Ablation study: LightGBM test MAE (s) when a group of features is removed, by horizon (min).",
                 label="tab:ablation", decimals=1)

# %% 13) Prediction latency (relevant for real-time operation) ----------------
lat = []
one = test[FEATURES].iloc[[0]]
batch = test[FEATURES].iloc[:10_000]
for mn, f1, fb in [
        ("lgb", lambda: lgb_model.predict(one, num_iteration=lgb_model.best_iteration),
                lambda: lgb_model.predict(batch, num_iteration=lgb_model.best_iteration))] + \
        ([("xgb", lambda: xgb_model.predict(xgb.DMatrix(to_xgb(one), enable_categorical=True),
                                            iteration_range=(0, xgb_model.best_iteration + 1)),
                  lambda: xgb_model.predict(xgb.DMatrix(to_xgb(batch), enable_categorical=True),
                                            iteration_range=(0, xgb_model.best_iteration + 1)))]
         if "xgb" in pred else []) + \
        ([("mlp", lambda: mlp.predict(one), lambda: mlp.predict(batch))] if "mlp" in pred else []):
    t0 = time.time()
    for _ in range(50):
        f1()
    single = (time.time() - t0) / 50 * 1000
    t0 = time.time()
    fb()
    per = (time.time() - t0) / len(batch) * 1000
    lat.append({"Model": MODEL_NAMES[mn], "Training time (s)": dict(timing).get(mn, np.nan),
                "Single prediction (ms)": single, "Batch, per prediction (ms)": per})
r11 = pd.DataFrame(lat).set_index("Model")
print(r11.round(3).to_string())
U.save_table(r11, "R11_computation_time",
             caption=f"Training time and inference latency ({N_THREADS} CPU threads).",
             label="tab:latency", decimals=3)

# %% 14) Saving the predictions -----------------------------------------------
U.save_work(pred, "07_test_predictions")
U.log("Done.")
