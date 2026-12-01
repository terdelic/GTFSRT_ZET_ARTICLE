"""
04_ground_truth.py -- observed arrival times of the vehicles at the stops ("ground truth").

WHAT IT DOES
  For each trip and each stop, determines the moment when the vehicle arrived at the
  stop. The vehicle positions are available only at discrete moments (see the median
  interval in table R1), so the arrival time is obtained by LINEAR INTERPOLATION
  between the last record before and the first record after the "arrival point"
  (STOP_ARRIVAL_BUFFER_M before the stop):

        position (m)
          ^            o  <- first record after the arrival point (t_b, a_b)
          |          /
  arrival |- - - - -x- - -   T = t_a + (s - a_a) / (a_b - a_a) * (t_b - t_a)
   point  |        /
          |       o  <- last record before the arrival point (t_a, a_a)
          +-------------------> time

  An arrival is accepted only if these two records are at most MAX_GAP_FOR_PASSAGE_S
  apart -- otherwise, the interpolation would be unreliable.

  In addition, the OBSERVED delay at the stop = T - scheduled arrival time is computed.

INPUT   work/03_matched.parquet, work/02_trip_stops.parquet
OUTPUT  work/04_passages.parquet
        results/tables/Q_ground_truth.(csv|tex)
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

import numpy as np
import pandas as pd

import config as C
import common as U

U.ensure_dirs()

# %% 1) Loading ----------------------------------------------------------------
m = U.load_work("03_matched", columns=["tripKey", "startDate", "sde", "gtfs_trip_id", "route_id",
                                       "direction_id", "mode", "timestamp", "along_clean", "matched"])
m = m[m.matched].sort_values(["tripKey", "timestamp"]).reset_index(drop=True)
ts = U.load_work("02_trip_stops")
stops_by_trip = {tid: g for tid, g in ts.groupby("trip_id")}
U.log(f"Matched records: {len(m):,}, trips: {m.tripKey.nunique():,}")

# %% 2) Interpolation of the arrival time --------------------------------------
T_all = m.timestamp.to_numpy().astype(float)
A_all = m.along_clean.to_numpy()

out = []
for tk, idx in m.groupby("tripKey", sort=False).indices.items():
    first = idx[0]
    s = stops_by_trip[m.gtfs_trip_id.iat[first]]
    t, a = T_all[idx], A_all[idx]                       # time and position (monotonic, increasing)
    arr_pt = np.maximum(s.stop_along_m.to_numpy() - C.STOP_ARRIVAL_BUFFER_M, 0.0)

    # b = first record with position >= arrival point; a = the record before it
    b = np.searchsorted(a, arr_pt, side="left")
    ok = (b > 0) & (b < len(a))
    ia = np.clip(b - 1, 0, len(a) - 1)
    ib = np.clip(b, 0, len(a) - 1)
    gap = t[ib] - t[ia]
    span = a[ib] - a[ia]
    frac = np.where(span > 0, (arr_pt - a[ia]) / np.where(span > 0, span, 1.0), 0.0)
    T = t[ia] + frac * gap
    ok &= gap <= C.MAX_GAP_FOR_PASSAGE_S

    out.append(pd.DataFrame({
        "tripKey": tk,
        "k": s.k.to_numpy(),
        "T": np.where(ok, T, np.nan),          # observed arrival time (Unix s) or NaN
        "gap_s": np.where((b > 0) & (b < len(a)), gap, np.nan),
    }))
pas = pd.concat(out, ignore_index=True)

# %% 3) Stop attributes and scheduled arrival time -----------------------------
trip_info = m.drop_duplicates("tripKey").set_index("tripKey")[
    ["startDate", "sde", "gtfs_trip_id", "route_id", "direction_id", "mode"]]
pas = pas.join(trip_info, on="tripKey")
pas = pas.merge(ts[["trip_id", "k", "stop_id", "stop_sequence", "stop_along_m", "sched_arr_s", "n_stops"]],
                left_on=["gtfs_trip_id", "k"], right_on=["trip_id", "k"], how="left").drop(columns="trip_id")
pas["sched_epoch"] = pas.sde + pas.sched_arr_s                  # scheduled arrival (Unix s)
pas["obs_delay"] = pas["T"] - pas.sched_epoch                    # observed delay (s)
U.log(f"(trip, stop) pairs: {len(pas):,}; with a valid arrival time: "
      f"{pas['T'].notna().mean() * 100:.1f} %")

# %% 4) Quality check ----------------------------------------------------------
q = []
for mode, g in pas.groupby("mode"):
    inner = g[(g.k > 0)]                                         # the first stop is not counted
    q.append({"Mode": mode,
              "Trip-stop pairs": len(inner),
              "With valid arrival time (%)": U.pct(inner["T"].notna()),
              "Median bracketing gap (s)": inner.gap_s.median(),
              "Median observed delay (s)": inner.obs_delay.median(),
              "P10 observed delay (s)": inner.obs_delay.quantile(0.10),
              "P90 observed delay (s)": inner.obs_delay.quantile(0.90)})
q = pd.DataFrame(q)
print(q.to_string(index=False))
U.save_table(q, "Q_ground_truth",
             caption="Stop arrival times reconstructed from map-matched vehicle positions.",
             label="tab:groundtruth", index=False)

# %% 5) Saving -----------------------------------------------------------------
U.save_work(pas, "04_passages")
U.log("Done.")
