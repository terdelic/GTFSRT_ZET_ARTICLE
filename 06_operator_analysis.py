"""
06_operator_analysis.py -- accuracy of the arrival information published by ZET.

WHAT IT DOES
  For each next stop, the ZET GTFS-RT feed reports a delay. The predicted arrival
  that a passenger receives is therefore:
        scheduled arrival from the static timetable + current delay   (M1)
  Here, its accuracy is measured against the observed arrival (script 04) on ALL
  analysed days (this is not a trained model, so no separate test set is needed).

  1. Dynamics of the delay in the feed: how often and by how much it changes.
  2. Relation between the delay in the feed and the delay computed from the vehicle position.
  3. Error of M0 (timetable only) and M1 (timetable + delay) by prediction horizon
     and vehicle type.

INPUT   work/01_history.parquet, work/05_dataset.parquet
OUTPUT  results/tables/R3_delay_dynamics.(csv|tex)
        results/tables/R3_operator_accuracy.(csv|tex)
        results/figures/R3_operator_error_vs_horizon.(png|pdf)
RUNTIME  < 1 min
"""
# %% 0) Settings and imports ---------------------------------------------------
import sys
from pathlib import Path

try:                                    # when run as a script
    ROOT = Path(__file__).resolve().parent
except NameError:                       # when run as a cell in the VS Code interactive window
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import common as U

U.ensure_dirs()

# %% 1) Dynamics of the delay in the feed --------------------------------------
h = U.load_work("01_history", columns=["tripKey", "mode", "timestamp", "feed_delay"])
h = h.sort_values(["tripKey", "timestamp"])
h["d_delay"] = h.groupby("tripKey").feed_delay.diff()          # change with respect to the previous record
h["dt"] = h.groupby("tripKey").timestamp.diff()

ds = U.load_work("05_dataset", columns=["tripKey", "t", "mode", "split", "y", "n_ahead",
                                        "m0", "m1", "gps_delay_s", "feed_delay_s"])
obs = ds.drop_duplicates(["tripKey", "t"])                      # one row per vehicle record

rows = []
for mode, g in h.dropna(subset=["d_delay"]).groupby("mode"):
    ch = g.d_delay != 0
    o = obs[obs["mode"] == mode].dropna(subset=["feed_delay_s"])
    diff = o.feed_delay_s - o.gps_delay_s
    rows.append({"Mode": mode,
                 "Consecutive record pairs": len(g),
                 "Delay changed (%)": U.pct(ch),
                 "Median |change| (s)": g.d_delay[ch].abs().median(),
                 "P90 |change| (s)": g.d_delay[ch].abs().quantile(0.9),
                 "Median feed delay (s)": o.feed_delay_s.median(),
                 "Median position-based delay (s)": o.gps_delay_s.median(),
                 "Median |feed - position-based| (s)": diff.abs().median()})
dyn = pd.DataFrame(rows)
print(dyn.round(1).to_string(index=False))
U.save_table(dyn, "R3_delay_dynamics",
             caption=("Dynamics of the delay reported in the GTFS-RT feed and its relation to the "
                      "delay derived from the map-matched vehicle position."),
             label="tab:delay_dynamics", decimals=1, index=False)

# %% 2) Accuracy of the arrival information: M0 (timetable) and M1 (timetable + delay)
ds["hbin"] = U.horizon_bin(ds.y)
rows = []
for (mode, hb), g in ds.groupby(["mode", "hbin"], observed=True):
    e0 = g.m0 - g.y
    e1 = g.m1 - g.y
    rows.append({"Mode": mode, "Horizon (min)": hb, "Samples": len(g),
                 "MAE M0 (s)": e0.abs().mean(), "MAE M1 (s)": e1.abs().mean(),
                 "Bias M1 (s)": e1.mean(),
                 "P10 error M1 (s)": e1.quantile(0.1), "P90 error M1 (s)": e1.quantile(0.9),
                 "|error| M1 <= 60 s (%)": U.pct(e1.abs() <= 60)})
for mode, g in ds.groupby("mode"):
    e0, e1 = g.m0 - g.y, g.m1 - g.y
    rows.append({"Mode": mode, "Horizon (min)": "All", "Samples": len(g),
                 "MAE M0 (s)": e0.abs().mean(), "MAE M1 (s)": e1.abs().mean(),
                 "Bias M1 (s)": e1.mean(),
                 "P10 error M1 (s)": e1.quantile(0.1), "P90 error M1 (s)": e1.quantile(0.9),
                 "|error| M1 <= 60 s (%)": U.pct(e1.abs() <= 60)})
acc = pd.DataFrame(rows).sort_values(["Mode"], kind="stable")
print(acc.round(1).to_string(index=False))
U.save_table(acc, "R3_operator_accuracy",
             caption=("Accuracy of the arrival information derived from the static timetable (M0) and from "
                      "the timetable shifted by the delay reported in the GTFS-RT feed (M1), all eight days. "
                      "Error = predicted minus actual time to arrival."),
             label="tab:operator_accuracy", decimals=1, index=False)

# %% 3) Figure: error distribution by horizon (median and P10-P90) -------------
ds["hmin"] = np.floor(ds.y / 60)                                # 1 min classes
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, mode in zip(axes, ["tram", "bus"]):
    g = ds[(ds["mode"] == mode) & (ds.y < 30 * 60)]              # shown up to 30 min
    for col, name, colr in [("m0", "M0: timetable", "#9e9e9e"),
                            ("m1", "M1: timetable + feed delay", "#c0504d")]:
        e = (g[col] - g.y).groupby(g.hmin)
        q = e.quantile([0.1, 0.5, 0.9]).unstack()
        x = q.index + 0.5
        ax.fill_between(x, q[0.1], q[0.9], color=colr, alpha=0.2)
        ax.plot(x, q[0.5], color=colr, lw=1.8, label=f"{name} (median, P10-P90)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Tram" if mode == "tram" else "Bus")
    ax.set_xlabel("Actual time to arrival (min)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Prediction error (s)")
axes[0].legend(loc="upper left", fontsize=8)
U.save_figure(fig, "R3_operator_error_vs_horizon")
U.log("Done.")
