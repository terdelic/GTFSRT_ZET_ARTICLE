"""
03_map_matching.py -- map matching of the vehicle GPS positions and correction of the "next stop".

WHAT IT DOES
  1. Projects each GPS record of a vehicle onto the shape of its trip -> "along" =
     distance traveled from the start of the shape in meters.
     The projection is SEQUENTIAL: a new position is searched for only within a
     window around the previous one (a vehicle cannot jump 3 km ahead or move
     500 m back), which resolves loops and terminals where the shape passes the
     same location twice.
  2. Determines the ACTUAL next stop from the position on the shape (first stop
     ahead of the vehicle).
  3. Compares it with the next stop reported in the ZET GTFS-RT feed
     (stopId/stopSequence).
  4. Checks what the stop in the feed is based on: the position of the vehicle
     or the timetable (scheduled sequence of stops)?

INPUT   work/01_history.parquet, work/02_shapes.parquet, work/02_trip_stops.parquet
OUTPUT  work/03_matched.parquet
        results/tables/R2_next_stop_offsets.(csv|tex)
        results/tables/R2_next_stop_agreement.(csv|tex)
        results/tables/Q_map_matching.(csv|tex)
        results/figures/R2_next_stop_offsets.(png|pdf)
        results/figures/R2_example_trip.(png|pdf)
RUNTIME  ~1-4 min (loop over ~32,000 trips)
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

# %% 1) Loading ----------------------------------------------------------------
hist = U.load_work("01_history")
shapes = U.load_work("02_shapes")
ts = U.load_work("02_trip_stops")
U.log(f"Records: {len(hist):,}, trips: {hist.tripKey.nunique():,}")

# {shape_id: (x, y, cum)} and {trip_id: stop positions along the shape (m), ordered by k}.
shape_arr = {sid: (g.x.to_numpy(), g.y.to_numpy(), g.cum.to_numpy())
             for sid, g in shapes.groupby("shape_id")}
stop_arr = {tid: g.stop_along_m.to_numpy() for tid, g in ts.groupby("trip_id")}

# The records of a trip are processed in temporal order. reset_index gives the row
# positions 0..N-1, so that the positions from groupby(...).indices match the rows.
hist = hist.sort_values(["tripKey", "timestamp"]).reset_index(drop=True)
hist["x"], hist["y"] = U.to_xy(hist.latitude, hist.longitude)


# %% 2) Sequential map matching ------------------------------------------------
def match_trip(px, py, t, sx, sy, cum):
    """Return (along, dist) for all records of one trip (NaN = record not matched).

    For the first record, the EARLIEST sufficiently close position on the shape is
    selected (the vehicle usually starts at the first stop; on circular routes the
    start and the end are at the same location, so the "nearest" position could be
    the end of the shape).
    For each subsequent record, the position is searched for in the window
        [running_max - BACKWARD_TOL,  running_max + MAX_SPEED * dt + SEARCH_MARGIN]
    and the segment nearest to the GPS point within the window is selected.
    """
    # dist[i, j]  = distance of record i from segment j (m),
    # along[i, j] = position of the projection of record i on segment j (m).
    dist, along = U.project_on_polyline(px, py, sx, sy, cum)
    n = len(px)
    out_a = np.full(n, np.nan)
    out_d = np.full(n, np.nan)
    run_max, last_t = None, None          # furthest position reached so far, time of the last matched record
    for i in range(n):
        d, a = dist[i], along[i]
        near = d <= C.MAX_OFF_ROUTE_M
        if run_max is None:
            if not near.any():            # vehicle not yet on the route (e.g., coming from the depot)
                continue
            j = np.flatnonzero(near)[np.argmin(a[near])]          # earliest close position
        else:
            lo = run_max - C.BACKWARD_TOL_M
            hi = run_max + C.MAX_SPEED_MS * (t[i] - last_t) + C.SEARCH_MARGIN_M
            ok = near & (a >= lo) & (a <= hi)
            if not ok.any():
                continue                                           # record is discarded (off route / GPS jump)
            j = np.flatnonzero(ok)[np.argmin(d[ok])]
        out_a[i], out_d[i] = a[j], d[j]
        run_max = a[j] if run_max is None else max(run_max, a[j])
        last_t = t[i]
    return out_a, out_d


U.log("Map matching of the records (this takes a few minutes) ...")
trip_shape = ts.drop_duplicates("trip_id").set_index("trip_id").shape_id
along = np.full(len(hist), np.nan)
dist = np.full(len(hist), np.nan)
groups = hist.groupby("tripKey", sort=False).indices          # tripKey -> row positions
X, Y, T = hist.x.to_numpy(), hist.y.to_numpy(), hist.timestamp.to_numpy()
TRIP = hist.gtfs_trip_id.to_numpy()
for n_done, (tk, idx) in enumerate(groups.items(), start=1):
    sx, sy, cum = shape_arr[trip_shape[TRIP[idx[0]]]]
    a, d = match_trip(X[idx], Y[idx], T[idx], sx, sy, cum)
    along[idx], dist[idx] = a, d
    if n_done % 5000 == 0:
        U.log(f"  ... {n_done:,} / {len(groups):,} trips")
hist["along_m"] = along
hist["dist_m"] = dist
hist["matched"] = ~np.isnan(along)

# Monotonic position: small backward moves (<= BACKWARD_TOL_M, GPS noise) are removed
# with the running maximum within the trip (NaN stays NaN).
hist["along_clean"] = hist.groupby("tripKey").along_m.cummax()
n_ok = hist.groupby("tripKey").matched.transform("sum")
hist.loc[n_ok < C.MIN_POINTS_PER_TRIP, "matched"] = False     # too short trips
U.log(f"Matched to the shape: {hist.matched.mean() * 100:.1f} % of records.")

# %% 3) Actual next stop and the stop reported in the feed ---------------------
# k = index of the stop within the trip (0 = first stop).
# Actual next stop = first stop whose "arrival point" (STOP_ARRIVAL_BUFFER_M
# before the stop) is ahead of the current position of the vehicle.
next_k = np.full(len(hist), -1, dtype="int16")               # -1 = unknown (record not matched)
a_all = hist.along_clean.to_numpy()
trip_all = hist.gtfs_trip_id.to_numpy()
for tk, idx in groups.items():
    sa = stop_arr[trip_all[idx[0]]] - C.STOP_ARRIVAL_BUFFER_M
    a = a_all[idx]
    # Number of arrival points <= vehicle position = index of the first stop AHEAD
    # of the vehicle, e.g., sa = [-30, 370, 770], a = 500 -> 2.
    nk = np.searchsorted(sa, a, side="right")
    next_k[idx] = np.where(np.isnan(a), -1, nk)
hist["next_k"] = next_k

# Stop reported in the feed (stopSequence) -> k.
seq2k = ts[["trip_id", "stop_sequence", "k"]].rename(columns={"trip_id": "gtfs_trip_id",
                                                              "stop_sequence": "stopSequence",
                                                              "k": "feed_k"})
hist = hist.merge(seq2k.astype({"stopSequence": "float64"}), on=["gtfs_trip_id", "stopSequence"], how="left")

# Reference next stops derived from the timetable: the stop that would be "next"
# if the vehicle ran exactly on schedule (sched), or on schedule + the delay reported
# in the feed (schedDelay).
ts_n = ts.groupby("trip_id").size()
hist["tod_service_s"] = hist.timestamp - hist.sde              # seconds from the start of the service day
sched_by_trip = {tid: g.sched_arr_s.to_numpy() for tid, g in ts.groupby("trip_id")}
sched_next = np.full(len(hist), -1, dtype="int16")
schedDelay_next = np.full(len(hist), -1, dtype="int16")
tod_all = hist.tod_service_s.to_numpy()
dly_all = np.nan_to_num(hist.feed_delay.to_numpy())
trip_all = hist.gtfs_trip_id.to_numpy()
for tk, idx in hist.groupby("tripKey", sort=False).indices.items():
    sch = sched_by_trip[trip_all[idx[0]]]
    # Timetable: next = first stop whose scheduled arrival is LATER than now.
    sched_next[idx] = np.searchsorted(sch, tod_all[idx], side="right")
    # Timetable + delay: a vehicle delayed by d seconds should be where it was
    # scheduled to be d seconds ago -> (now - d) is compared with the timetable.
    schedDelay_next[idx] = np.searchsorted(sch, tod_all[idx] - dly_all[idx], side="right")
hist["sched_next_k"] = sched_next
hist["schedDelay_next_k"] = schedDelay_next

hist["n_stops"] = hist.gtfs_trip_id.map(ts_n).astype("int16")

# %% 4) Quality of map matching ------------------------------------------------
q = []
for mode, g in hist.groupby("mode"):
    q.append({"Mode": mode, "Records": len(g),
              "Matched (%)": U.pct(g.matched),
              "Median distance to shape (m)": g.dist_m.median(),
              "P95 distance to shape (m)": g.dist_m.quantile(0.95),
              # records corrected by the running maximum (> 1 m behind the furthest position)
              "Small backward moves (%)": U.pct((g.along_clean - g.along_m) > 1)})
q = pd.DataFrame(q)
print(q.to_string(index=False))
U.save_table(q, "Q_map_matching", caption="Quality of map matching of vehicle positions.",
             label="tab:mapmatch", index=False)

# %% 5) R2 -- offset of the next stop reported in the feed from the actual one ---
# Only records when the vehicle is on the route between the first and the last stop.
ok = (hist.matched & (hist.next_k >= 1) & (hist.next_k < hist.n_stops)
      & hist.feed_k.notna())
v = hist[ok].copy()
# Offset in stops: negative = the reported stop has already been passed,
# positive = the reported stop is further ahead.
v["off_feed"] = (v.feed_k - v.next_k).astype(int)
U.log(f"Records for the comparison of the next stop: {len(v):,}")


def offset_dist(s):
    """Distribution of the offsets in the classes <=-3, -2, -1, 0, +1, +2, >=+3 (in %)."""
    c = s.clip(-3, 3).value_counts(normalize=True).reindex(range(-3, 4), fill_value=0) * 100
    c.index = ["<=-3", "-2", "-1", "0", "+1", "+2", ">=+3"]
    return c


rows = []
for mode, g in v.groupby("mode"):
    rows.append(offset_dist(g.off_feed).rename(f"GTFS-RT feed ({mode})"))
r2 = pd.DataFrame(rows)
r2.index.name = "Source"
print(r2.round(1).to_string())
U.save_table(r2, "R2_next_stop_offsets",
             caption=("Difference (in stops) between the next stop reported by the source and the "
                      "actual next stop derived from the map-matched vehicle position. "
                      "Negative values: the reported stop has already been passed; "
                      "positive values: the reported stop is further ahead (share of records, \\%)."),
             label="tab:nextstop_offsets", decimals=1)

# What is the stop in the feed based on? Agreement with (a) the position of the
# vehicle, (b) the timetable, (c) the timetable + delay.
agree = []
for mode, g in v.groupby("mode"):
    agree.append({"Mode": mode, "Records": len(g),
                  "Feed = position-based (%)": U.pct(g.feed_k == g.next_k),
                  "Feed = timetable-based (%)": U.pct(g.feed_k == g.sched_next_k),
                  "Feed = timetable+delay (%)": U.pct(g.feed_k == g.schedDelay_next_k),
                  "Mean |offset| feed": g.off_feed.abs().mean()})
agree = pd.DataFrame(agree)
print(agree.round(1).to_string(index=False))
U.save_table(agree, "R2_next_stop_agreement",
             caption="Agreement of the reported next stop with the position-based and timetable-based next stop.",
             label="tab:nextstop_agreement", decimals=1, index=False, wide=True)

# %% 6) Figures ----------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, mode in zip(axes, ["tram", "bus"]):
    sub = r2.loc[[f"GTFS-RT feed ({mode})"]].T
    sub.plot.bar(ax=ax, width=0.6, color=["#c0504d"], rot=0, legend=False)
    ax.set_title("Tram" if mode == "tram" else "Bus")
    ax.set_xlabel("Reported next stop minus actual next stop (stops)")
    ax.set_ylabel("Share of records (%)")
    ax.grid(axis="y", alpha=0.3)
U.save_figure(fig, "R2_next_stop_offsets")

# Example of one tram trip: time-distance diagram of (a) the actual position of the
# vehicle, (b) the position according to the timetable, and (c) the stop reported in
# the feed. A "typical" trip is selected: the whole trip is recorded, and the share
# of records with a wrong reported stop is close to the median.
first_a = hist[hist.matched].groupby("tripKey").along_clean.agg(["min", "max", "size"])
first_a["len"] = hist.groupby("tripKey").gtfs_trip_id.first().map(ts.groupby("trip_id").route_len_m.first())
# trips recorded almost completely: start within 300 m from the beginning, reach more
# than 90 % of the route length, and have more than 60 records
full = first_a[(first_a["min"] < 300) & (first_a["max"] > 0.9 * first_a["len"]) & (first_a["size"] > 60)].index
vt = v[(v["mode"] == "tram") & v.tripKey.isin(full)]
share = vt.groupby("tripKey").off_feed.apply(lambda s_: (s_ != 0).mean())
ex_key = (share - share.median()).abs().idxmin()
e = hist[(hist.tripKey == ex_key) & hist.matched].copy()
e_st = ts[ts.trip_id == e.gtfs_trip_id.iat[0]]
t0 = e.timestamp.min()
tm = (e.timestamp - t0) / 60
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(tm, e.along_clean / 1000, "k-", lw=1.6, label="Actual position (map-matched GPS)")
# position according to the timetable: linear interpolation between scheduled arrivals
sched_pos = np.interp(e.tod_service_s, e_st.sched_arr_s, e_st.stop_along_m)
ax.plot(tm, sched_pos / 1000, "--", color="#4f81bd", lw=1.2, label="Position according to timetable")
feed_pos = e.feed_k.map(e_st.set_index("k").stop_along_m)
ax.plot(tm, feed_pos / 1000, ".", color="#c0504d", ms=4, label="Next stop reported by GTFS-RT feed")
for s_ in e_st.stop_along_m:
    ax.axhline(s_ / 1000, color="grey", lw=0.4, alpha=0.4)
ax.set_xlabel("Time since first record (min)")
ax.set_ylabel("Distance along route (km)")
ax.set_title(f"Tram route {e.route_id.iat[0]}, trip {e.tripId.iat[0]} ({e.startDate.iat[0]})")
ax.legend(loc="lower right")
U.save_figure(fig, "R2_example_trip")

# %% 7) Saving -----------------------------------------------------------------
keep = ["tripKey", "startDate", "serviceDate", "sde", "tripId", "gtfs_trip_id", "route_id", "direction_id", "mode",
        "routeDirection", "timestamp", "lag_s", "feed_delay", "stopSequence", "seg_cur",
        "along_m", "along_clean", "dist_m", "matched", "next_k", "feed_k",
        "sched_next_k", "n_stops"]
U.save_work(hist[keep], "03_matched")
U.log("Done.")
