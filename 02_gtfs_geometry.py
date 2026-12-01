"""
02_gtfs_geometry.py -- route geometry and stop positions along the route (static GTFS).

WHAT IT DOES
  1. Loads the route shapes (shapes.txt) and converts them to local coordinates in meters.
  2. For each stop pattern (same shape + same sequence of stops), determines the
     distance of each stop from the start of the shape ("along", in meters).
     The ZET GTFS feed does NOT contain the shape_dist_traveled column, so it is computed here.
  3. Builds the trip_stops table: for each trip and each stop -> stop index k,
     scheduled arrival/departure time (s from the start of the service day), and
     position along the shape.

PLACEMENT OF STOPS ON THE SHAPE
  A stop is projected onto the nearest segment of the shape. The problem are shapes
  that pass the same location twice (terminal loops): the nearest segment may belong
  to the "wrong pass". Therefore, dynamic programming (Viterbi) is used: for each
  stop, several candidates (local minima of the distance) are taken, and the
  combination with the smallest total distance is selected UNDER THE CONDITION that
  the stop positions increase in the order in which the vehicle serves the stops.

INPUT   GTFS versions selected in script 01, work/01_history.parquet (list of used trips)
        When several GTFS versions are used, trip_id and shape_id carry the version
        prefix ('<file>:<id>'), so shapes and trips of different versions are not mixed.
OUTPUT  work/02_shapes.parquet, work/02_trip_stops.parquet
        results/tables/Q_gtfs_geometry.(csv|tex)   -- quality check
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

# %% 1) Trips that are needed --------------------------------------------------
# Only the trips that appear in the GPS records are processed.
h = U.load_work("01_history", columns=["gtfs_trip_id", "feed"])
used_trips = h.gtfs_trip_id.unique()
used_feeds = sorted(h.feed.unique())                 # GTFS versions selected by script 01
del h
U.log(f"GTFS trips that appear in the data: {len(used_trips):,} "
      f"(versions: {', '.join(used_feeds)})")

trips = U.read_gtfs_multi("trips", used_feeds)
trips = trips[trips.trip_id.isin(used_trips)][["feed", "trip_id", "route_id", "direction_id", "shape_id"]]
routes = U.read_gtfs_multi("routes", used_feeds)[["feed", "route_id", "route_short_name", "route_type"]]
trips = trips.merge(routes, on=["feed", "route_id"], how="left")
trips["mode"] = np.where(trips.route_type == 0, "tram", "bus")   # GTFS: 0 = tram, 3 = bus

# %% 2) Shapes -> meters -------------------------------------------------------
shapes = U.read_gtfs_multi("shapes", used_feeds)
shapes = shapes[shapes.shape_id.isin(trips.shape_id.unique())]
shapes = shapes.sort_values(["shape_id", "shape_pt_sequence"]).reset_index(drop=True)
shapes["x"], shapes["y"] = U.to_xy(shapes.shape_pt_lat, shapes.shape_pt_lon)
# Cumulative distance from the start of the shape (m); replaces shape_dist_traveled,
# which is not published by ZET.
step = np.hypot(shapes.groupby("shape_id").x.diff(), shapes.groupby("shape_id").y.diff()).fillna(0)
shapes["cum"] = step.groupby(shapes.shape_id).cumsum()

U.log(f"Shapes: {shapes.shape_id.nunique()}, points: {len(shapes):,}, "
      f"median length: {shapes.groupby('shape_id').cum.max().median() / 1000:.1f} km")

# {shape_id: (x, y, cum)} as numpy arrays for fast access in the loop below.
shape_arr = {sid: (g.x.to_numpy(), g.y.to_numpy(), g.cum.to_numpy())
             for sid, g in shapes.groupby("shape_id")}
# %% 3) Stops and timetable ----------------------------------------------------
st = U.read_gtfs_multi("stop_times", used_feeds)
st = st[st.trip_id.isin(used_trips)]
st = st.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)
# Scheduled times in seconds from the start of the service day ("07:15:30" -> 26130;
# GTFS times can exceed 24:00 for trips after midnight).
st["sched_arr_s"] = U.gtfs_time_to_seconds(st.arrival_time)
st["sched_dep_s"] = U.gtfs_time_to_seconds(st.departure_time)
stops = U.read_gtfs_multi("stops", used_feeds)[["feed", "stop_id", "stop_name", "stop_lat", "stop_lon"]]
st = st.merge(stops, on=["feed", "stop_id"], how="left")      # stop coordinates from the same version
# k is used instead of stop_sequence, as stop_sequence does not have to start at 1
# or be consecutive.
st["k"] = st.groupby("trip_id").cumcount()          # 0, 1, 2, ... index of the stop within the trip

# Stop pattern = shape + exact sequence of stops. Many trips share the same pattern,
# so the stops are placed on the shape only once per pattern.
seq = st.groupby("trip_id").stop_id.agg("|".join).rename("stop_list")
trips = trips.merge(seq, left_on="trip_id", right_index=True)
trips["pattern_id"] = pd.factorize(trips.shape_id + "#" + trips.stop_list)[0]
U.log(f"Different stop patterns (shape + sequence of stops): {trips.pattern_id.nunique()}")


# %% 4) Placement of stops on the shape (Viterbi) ------------------------------
def locate_stops(qx, qy, sx, sy, cum, cand_margin_m=50.0):
    """Return (along, dist, ok) for each stop of a pattern.

    qx, qy   -- coordinates of the stops in the order in which the trip serves them
    sx, sy   -- points of the shape; cum -- cumulative length of the shape
    ok       -- False if no monotonic solution exists and the fallback was used
    """
    # dist[i, j]  = distance of stop i from segment j (m),
    # along[i, j] = position of the projection of stop i on segment j, measured
    #               from the start of the shape (m).
    dist, along = U.project_on_polyline(qx, qy, sx, sy, cum)
    n = len(qx)
    # 4a) Candidates: local minima of the distance that are at most cand_margin_m
    #     worse than the nearest segment. A shape that passes a stop twice (loop)
    #     produces two local minima, i.e., two candidates.
    cands = []
    for i in range(n):
        d = dist[i]
        left = np.r_[np.inf, d[:-1]]
        right = np.r_[d[1:], np.inf]
        idx = np.flatnonzero((d <= d.min() + cand_margin_m) & (d <= left) & (d <= right))
        if len(idx) == 0:
            idx = np.array([d.argmin()])
        cands.append((along[i, idx], d[idx]))
    # 4b) Viterbi: minimize the sum of distances subject to along_i >= along_(i-1)
    cost = cands[0][1].copy()
    back = []
    for i in range(1, n):
        a_prev = cands[i - 1][0]
        a_cur, d_cur = cands[i]
        allowed = a_cur[:, None] >= a_prev[None, :] - 1.0       # (current x previous), 1 m tolerance
        total = np.where(allowed, cost[None, :], np.inf)
        back.append(total.argmin(axis=1))
        cost = total.min(axis=1) + d_cur
    if not np.isfinite(cost).any():
        # No monotonic solution (very rare) -> nearest segment and running maximum.
        best = dist.argmin(axis=1)
        a = np.maximum.accumulate(along[np.arange(n), best])
        return a, dist[np.arange(n), best], False
    # 4c) Backtracking along the best path
    j = int(cost.argmin())
    pick = [j]
    for i in range(n - 1, 0, -1):
        j = int(back[i - 1][j])
        pick.append(j)
    pick = pick[::-1]
    a = np.array([cands[i][0][pick[i]] for i in range(n)])
    d = np.array([cands[i][1][pick[i]] for i in range(n)])
    return a, d, True


# One (first) trip per pattern: all trips of a pattern have the same shape and stops.
first_trip = trips.drop_duplicates("pattern_id").set_index("pattern_id")
res = []
n_fallback = 0
for pid, row in first_trip.iterrows():
    g = st[st.trip_id == row.trip_id]
    qx, qy = U.to_xy(g.stop_lat, g.stop_lon)
    sx, sy, cum = shape_arr[row.shape_id]
    a, d, ok = locate_stops(qx, qy, sx, sy, cum)
    n_fallback += (not ok)
    res.append(pd.DataFrame({"pattern_id": pid, "k": np.arange(len(g)),
                             "stop_along_m": a, "stop_dist_m": d,
                             "route_len_m": cum[-1]}))
pat = pd.concat(res, ignore_index=True)
U.log(f"Stops placed on {len(first_trip)} patterns (without a monotonic solution: {n_fallback}).")

# %% 5) Table trip_stops -------------------------------------------------------
ts = st[["trip_id", "k", "stop_sequence", "stop_id", "stop_name", "sched_arr_s", "sched_dep_s"]]
ts = ts.merge(trips[["trip_id", "pattern_id", "route_id", "route_short_name",
                     "direction_id", "shape_id", "mode"]], on="trip_id")
# The stop positions computed for a pattern are transferred to all its trips.
ts = ts.merge(pat, on=["pattern_id", "k"])
ts["n_stops"] = ts.groupby("trip_id").k.transform("size").astype("int16")
ts["direction_id"] = ts.direction_id.astype("int8")
ts = ts.sort_values(["trip_id", "k"]).reset_index(drop=True)

# Check: the stop positions must not decrease along a trip (1 m tolerance).
assert (ts.groupby("trip_id").stop_along_m.diff().dropna() >= -1.0).all()

# %% 6) Quality check ----------------------------------------------------------
q = []
for mode, g in ts.groupby("mode"):
    tt = trips[trips["mode"] == mode]
    q.append({"Mode": mode,
              "Routes": tt.route_id.nunique(),
              # shapes and patterns are counted without the version prefix
              # (the same shape in two versions is counted once)
              "Shapes": tt.shape_id.str.split(":", n=1).str[1].nunique(),
              "Stop patterns": (tt.shape_id.str.split(":", n=1).str[1] + "#" + tt.stop_list).nunique(),
              "Trips": tt.trip_id.nunique(),
              "Stops per trip (mean)": g.groupby("trip_id").size().mean(),
              "Median stop-to-shape distance (m)": g.stop_dist_m.median(),
              f"Stops > {C.STOP_MATCH_MAX_DIST_M} m from shape (%)":
                  U.pct(g.stop_dist_m > C.STOP_MATCH_MAX_DIST_M)})
q = pd.DataFrame(q)
print(q.to_string(index=False))
U.save_table(q, "Q_gtfs_geometry", caption="Static GTFS geometry used for map matching.",
             label="tab:gtfs_geometry", index=False)

# %% 7) Saving -----------------------------------------------------------------
U.save_work(shapes[["shape_id", "shape_pt_sequence", "x", "y", "cum"]], "02_shapes")
U.save_work(ts, "02_trip_stops")
U.log("Done.")
