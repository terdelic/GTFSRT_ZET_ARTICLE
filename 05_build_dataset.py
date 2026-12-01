"""
05_build_dataset.py -- construction of the dataset for arrival time prediction.

BASIC IDEA
  Each valid vehicle record (moment t, position along the shape) is one "prediction
  moment". For this moment, the arrival time is predicted for each of the next
  MAX_STOPS_AHEAD (config.py) stops. One row of the dataset = pair
  (vehicle record, target stop k):

      y = T_k - t      (actual remaining time until the arrival at stop k, in seconds)

  T_k is the observed arrival time from script 04, and t is the GPS time of the record.

FEATURES (all known at the moment t, no "look-ahead")
  - static:        route, direction, tram/bus, distance to the stop, number of
                   stops to the target, distance traveled, scheduled remaining time
  - real-time:     delay reported in the feed, delay computed from the vehicle
                   position (gps_delay), speed in the last 60 s, time since the
                   arrival at the previous stop
  - leader:        the last vehicle of the same route and direction that has already
                   arrived at the target stop -- its travel time from the previous
                   stop to the target stop and how long ago it arrived
  - history (historical estimator of the application, M2): trimmed mean (P20-P80) of
                   the historical travel times for the same key (route, direction,
                   segment, stop)
  - time:          time of day (sin/cos), holiday period

  The historical values (M2) are computed "leave-one-day-out": for a row of day d,
  the history of ALL OTHER days except the test day is used -- the test day never
  enters the history (no leakage of information from the test set into training).

INPUT   work/03_matched.parquet, work/04_passages.parquet, work/02_trip_stops.parquet
OUTPUT  work/05_dataset.parquet   -- dataset for machine learning (sample of OBS_SAMPLE_FRAC records)
        work/05_pool.parquet      -- compact history of ALL records (for M3 in script 07)
        results/tables/Q_dataset_split.(csv|tex)
RUNTIME  ~1-6 min, up to ~3-4 GB RAM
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
# Fixed seed: every run selects the SAME random sample of records.
rng = np.random.default_rng(C.RANDOM_SEED)

# %% 1) Loading ----------------------------------------------------------------
# sde = Unix time of the start of the service day; routeDirection and seg_cur =
# direction and route segment as used by the application (key of M2);
# along_clean = position along the shape (m); next_k = actual next stop.
m = U.load_work("03_matched", columns=[
    "tripKey", "startDate", "sde", "route_id", "direction_id", "mode", "routeDirection",
    "timestamp", "feed_delay", "seg_cur", "along_clean", "matched", "next_k", "n_stops"])
m = m[m.matched].drop(columns="matched").sort_values(["tripKey", "timestamp"]).reset_index(drop=True)
pas = U.load_work("04_passages").sort_values(["tripKey", "k"]).reset_index(drop=True)
ts = U.load_work("02_trip_stops", columns=["trip_id", "route_len_m"]).drop_duplicates("trip_id")
U.log(f"Records: {len(m):,}; (trip, stop) pairs: {len(pas):,}")

# %% 2) Encoding of categories as integers -------------------------------------
route_codes = {r: i for i, r in enumerate(sorted(pas.route_id.unique()))}
stop_codes = {s: i for i, s in enumerate(sorted(pas.stop_id.unique()))}
m["routeDirection"] = m.routeDirection.fillna("NA")
rdir_codes = {r: i for i, r in enumerate(sorted(m.routeDirection.unique()))}

# Flat arrays per trip: the stops of the trip with index tid are at the positions
# start[tid] ... start[tid] + n_stops[tid] - 1 (ordered by k = 0, 1, ...).
pas["tid"] = pd.factorize(pas.tripKey)[0]
tid_of = dict(zip(pas.tripKey, pas.tid))
tid_arr = pas.tid.to_numpy()
start = np.r_[0, np.flatnonzero(np.diff(tid_arr)) + 1]      # first row of each trip
nstop = pas.groupby("tid").size().to_numpy()
SA = pas.stop_along_m.to_numpy()                 # stop position along the shape (m)
SCH = pas.sched_arr_s.to_numpy().astype(float)   # scheduled arrival (s from the start of the service day)
TT = pas["T"].to_numpy()                         # observed arrival (Unix s) or NaN
SC = pas.stop_id.map(stop_codes).to_numpy()      # stop code
route_len = pas.groupby("tid").gtfs_trip_id.first().map(ts.set_index("trip_id").route_len_m).to_numpy()

# Observed arrivals used for the leader features (valid arrivals only). The column
# types must match those in the table of rows (d), as merge_asof in step 3g joins on them.
P = pas.loc[pas["T"].notna(), ["tid", "startDate", "route_id", "direction_id", "stop_id", "k",
                               "T", "obs_delay"]].copy()
P["route_code"] = P.route_id.map(route_codes).astype("int32")
P["stop_code"] = P.stop_id.map(stop_codes).astype("int32")
P["direction_id"] = P.direction_id.astype("int32")


# %% 3) Construction of the rows of one day ------------------------------------
def build_day(day: str):
    """Return (ml_rows, pool_rows) for one service day."""
    o = m[m.startDate == day]
    tid = o.tripKey.map(tid_of).to_numpy()
    t = o.timestamp.to_numpy().astype(float)
    a = o.along_clean.to_numpy()

    # 3a) Speed in the last SPEED_WINDOW_S seconds: the last record of the same trip
    #     that is at least SPEED_WINDOW_S old. ck encodes (trip, time) as one increasing
    #     number, so searchsorted can be used (10^7 s is longer than any service day).
    ck = tid.astype(np.int64) * 10_000_000 + (t - t.min()).astype(np.int64)
    j = np.searchsorted(ck, ck - C.SPEED_WINDOW_S, side="right") - 1
    jj = np.clip(j, 0, None)
    same = (j >= 0) & (tid[jj] == tid)              # the earlier record must belong to the same trip
    speed = np.where(same, (a - a[jj]) / np.maximum(t - t[jj], 1.0), np.nan)

    # 3b) Only records when the vehicle is on the route, after the departure from the
    #     first stop (records while waiting at the terminal are not used).
    nk = o.next_k.to_numpy().astype(int)
    ns = nstop[tid]
    s0 = SA[start[tid]]
    keep = (nk >= 1) & (nk < ns) & (a >= s0 + C.MIN_DIST_FROM_FIRST_STOP_M)
    o = o[keep]
    tid, t, a, nk, ns, speed = tid[keep], t[keep], a[keep], nk[keep], ns[keep], speed[keep]
    sde = o.sde.to_numpy()
    n_obs = len(o)

    # 3c) Scheduled time at the current position (interpolation between the previous
    #     and the next stop) and the delay computed from the position.
    ip = start[tid] + nk - 1                        # index of the previous stop in the flat array
    inx = start[tid] + nk                           # index of the next stop
    frac = np.clip((a - SA[ip]) / np.maximum(SA[inx] - SA[ip], 1.0), 0.0, 1.0)
    sched_pos = SCH[ip] + frac * (SCH[inx] - SCH[ip])
    gps_delay = (t - sde) - sched_pos               # > 0 = delayed, < 0 = ahead of schedule
    Tp = TT[ip]
    since_prev = np.where(Tp <= t, t - Tp, np.nan)  # time since the arrival at the previous stop

    # Local time in Zagreb and seconds from local midnight (time of day).
    lt = U.to_local(t)
    tod_s = (lt.dt.hour * 3600 + lt.dt.minute * 60 + lt.dt.second).to_numpy()

    # 3d) Expansion: each record x next MAX_STOPS_AHEAD stops.
    J = C.MAX_STOPS_AHEAD
    rep = np.repeat(np.arange(n_obs), J)            # index of the record
    jj = np.tile(np.arange(J), n_obs)               # 0 = next stop, 1 = the one after, ...
    kk = nk[rep] + jj                               # index of the target stop
    ok = kk < ns[rep]
    rep, jj, kk = rep[ok], jj[ok], kk[ok]
    fi = start[tid[rep]] + kk                       # index of the target stop in the flat array
    # TARGET: observed arrival time at the target stop - time of the record (s).
    y = TT[fi] - t[rep]
    ok = np.isfinite(y) & (y > 0) & (y <= C.MAX_HORIZON_S)
    rep, jj, kk, fi, y = rep[ok], jj[ok], kk[ok], fi[ok], y[ok]

    # 3e) Compact history for the historical estimator of the application (M2/M3) --
    #     ALL records. Key = (route, direction [routeDirection], vehicle segment
    #     [seg_cur], target stop), encoded as one integer.
    key_parts = (o.route_id.map(route_codes).to_numpy()[rep],
                 o.routeDirection.map(rdir_codes).to_numpy()[rep],
                 o.seg_cur.to_numpy().astype(np.int64)[rep],
                 SC[fi])
    key = np.ravel_multi_index(key_parts, KEY_DIMS).astype(np.int64)
    pool = pd.DataFrame({"key": key, "day": np.int8(DAY_IDX[day]), "tod_s": tod_s[rep].astype(np.int32),
                         "y": y.astype(np.float32)})

    # 3f) Sample for machine learning: OBS_SAMPLE_FRAC of the records are selected,
    #     each selected record enters with ALL its target stops.
    sampled = rng.random(n_obs) < C.OBS_SAMPLE_FRAC
    s = sampled[rep]
    rep, jj, kk, fi, y, key = rep[s], jj[s], kk[s], fi[s], y[s], key[s]
    r_ip = ip[rep]
    sched_k = SCH[fi]                               # scheduled arrival at the target stop
    d = pd.DataFrame({
        # --- identifiers (not used as features) ---
        "tripKey": o.tripKey.to_numpy()[rep],
        "startDate": day,
        "route_id": o.route_id.to_numpy()[rep],
        "mode": o["mode"].to_numpy()[rep],
        "t": t[rep],
        "k": kk.astype(np.int16),
        "stop_code": SC[fi].astype(np.int32),
        "prev_stop_code": SC[r_ip].astype(np.int32),
        "y": y.astype(np.float32),                  # TARGET
        "key": key,                                 # key of the historical estimator (M3 in script 07)
        "tod_s": tod_s[rep].astype(np.int32),
        # --- features ---
        "route_code": o.route_id.map(route_codes).to_numpy()[rep].astype(np.int32),
        "direction_id": o.direction_id.to_numpy()[rep].astype(np.int32),
        "is_tram": (o["mode"].to_numpy()[rep] == "tram").astype(np.int8),
        "n_ahead": (jj + 1).astype(np.int16),
        "dist_to_stop_m": (SA[fi] - C.STOP_ARRIVAL_BUFFER_M - a[rep]).astype(np.float32),
        "along_m": a[rep].astype(np.float32),
        "progress": (a[rep] / route_len[tid[rep]]).astype(np.float32),
        "target_k": kk.astype(np.int16),
        "sched_remaining_s": (sched_k - sched_pos[rep]).astype(np.float32),   # current position -> target
        "sched_tt_prev_s": (sched_k - SCH[r_ip]).astype(np.float32),          # previous stop -> target
        "gps_delay_s": gps_delay[rep].astype(np.float32),
        "feed_delay_s": o.feed_delay.to_numpy()[rep].astype(np.float32),
        "since_prev_s": since_prev[rep].astype(np.float32),
        "speed_60s_ms": speed[rep].astype(np.float32),
        "tod_h": (tod_s[rep] / 3600).astype(np.float32),
        "tod_sin": np.sin(2 * np.pi * tod_s[rep] / 86400).astype(np.float32),
        "tod_cos": np.cos(2 * np.pi * tod_s[rep] / 86400).astype(np.float32),
        # Day of week -- computed but NOT used in script 07, as the test day (Friday)
        # does not appear in the training set.
        "dow": np.int8(pd.Timestamp(day).dayofweek),
        "holiday": np.int8(day in C.HOLIDAY_PERIOD_DATES),
        # --- baselines ---
        # M0: timetable (scheduled arrival - now)
        "m0": (sde[rep] + sched_k - t[rep]).astype(np.float32),
    })
    # M1: ZET feed = timetable + current delay from the feed (if missing -> timetable)
    d["m1"] = (d.m0 + d.feed_delay_s.fillna(0)).astype(np.float32)
    # M1b: scheduled travel time from the CURRENT POSITION to the stop (not below 0)
    d["m1b"] = d.sched_remaining_s.clip(lower=0)

    # 3g) Leader: the last vehicle of the same route and direction that arrived at the
    #     target stop BEFORE the moment t (at most LEADER_MAX_AGE_S earlier).
    Pd = P[P.startDate == day].sort_values("T")
    d = d.sort_values("t")
    L = pd.merge_asof(d[["t", "route_code", "direction_id", "stop_code"]].reset_index(),
                      Pd[["T", "route_code", "direction_id", "stop_code", "tid", "obs_delay"]],
                      left_on="t", right_on="T", by=["route_code", "direction_id", "stop_code"],
                      direction="backward", allow_exact_matches=False,
                      tolerance=float(C.LEADER_MAX_AGE_S)).set_index("index")
    d["leader_age_s"] = (d.t - L["T"]).astype(np.float32)
    d["leader_delay_s"] = L.obs_delay.astype(np.float32)
    # Arrival of the leader at OUR previous stop -> its travel time previous -> target stop.
    Ptp = Pd.drop_duplicates(["tid", "stop_code"]).set_index(["tid", "stop_code"])["T"]
    lt_prev = Ptp.reindex(pd.MultiIndex.from_arrays([L.tid.fillna(-1).astype(int).to_numpy(),
                                                     d.prev_stop_code.to_numpy()])).to_numpy()
    tt = L["T"].to_numpy() - lt_prev
    d["leader_tt_s"] = np.where(tt > 0, tt, np.nan).astype(np.float32)
    # Ratio of the actual and scheduled travel time on this section (> 1 = slower than scheduled).
    d["leader_ratio"] = (d.leader_tt_s / d.sched_tt_prev_s.clip(lower=30)).astype(np.float32)
    # Remaining time estimated from the leader: its travel time previous -> target stop
    # minus the time OUR vehicle has already spent since the previous stop.
    d["leader_est_s"] = (d.leader_tt_s - d.since_prev_s).astype(np.float32)
    return d, pool


DAY_IDX = {d: i for i, d in enumerate(C.ANALYSIS_DATES)}       # day -> small integer (saves memory)
# Number of distinct values of each part of the key (needed for the encoding into one integer).
KEY_DIMS = (len(route_codes), len(rdir_codes), int(m.seg_cur.max()) + 1, len(stop_codes))

# %% 4) Rows per day -----------------------------------------------------------
ml_parts, pool_parts = [], []
for day in C.ANALYSIS_DATES:
    d, pool = build_day(day)
    ml_parts.append(d)
    pool_parts.append(pool)
    U.log(f"{day}: rows for learning {len(d):,}, history rows {len(pool):,}")
pool = pd.concat(pool_parts, ignore_index=True)
del pool_parts


# %% 5) Historical estimator of the application (M2): trimmed mean P20-P80, leave-one-day-out
def trimmed_stats(p: pd.DataFrame) -> pd.DataFrame:
    """For each key: 20 % trimmed mean of the historical y (P20-P80) and the number of records.

    p must be sorted by (key, y). Within each key, the values receive the rank
    r = 0..n-1, and the values with floor(0.2 n) <= r < n - floor(0.2 n) are kept,
    i.e., the smallest and the largest 20 % are discarded (same as common.trimmed_mean)."""
    g = p.groupby("key", sort=False)
    r = g.cumcount().to_numpy()
    n = g.y.transform("size").to_numpy()
    cut_lo = np.floor(C.TRIM_LOW * n + 1e-9)                  # +1e-9: protection against rounding
    cut_hi = np.floor(round(1 - C.TRIM_HIGH, 9) * n + 1e-9)
    keep = (r >= cut_lo) & (r < n - cut_hi)
    out = p[keep].groupby("key").y.mean().rename("hist_tm").to_frame()
    out["hist_n"] = g.size()                                   # number of ALL historical values
    return out


# Sorted once; filtering by days later preserves this order.
pool = pool.sort_values(["key", "y"], kind="stable").reset_index(drop=True)
POOL_DAYS = [DAY_IDX[d] for d in C.ANALYSIS_DATES if d != C.TEST_DATE]   # the test day is NEVER in the history
for i, day in enumerate(C.ANALYSIS_DATES):
    hist_days = [d for d in POOL_DAYS if d != DAY_IDX[day]]
    stats = trimmed_stats(pool[pool.day.isin(hist_days)])
    d = ml_parts[i].join(stats, on="key")
    d["hist_n"] = d.hist_n.fillna(0).astype(np.float32)
    d["hist_tm"] = d.hist_tm.astype(np.float32)
    # M2: history; if there is no history for the key -> scheduled travel time (M1b)
    d["m2"] = d.hist_tm.fillna(d.m1b).astype(np.float32)
    ml_parts[i] = d
    U.log(f"M2 for {day}: history exists for {100 * (d.hist_n > 0).mean():.1f} % of rows")

ds = pd.concat(ml_parts, ignore_index=True)
del ml_parts
ds["split"] = np.select([ds.startDate == C.TEST_DATE, ds.startDate == C.VAL_DATE],
                        ["test", "val"], default="train")

# %% 6) Table: size of the sets ------------------------------------------------
tab = (ds.groupby(["split", "mode"])
         .agg(Days=("startDate", "nunique"), Trips=("tripKey", "nunique"), Samples=("y", "size"),
              **{"Median y (s)": ("y", "median")})
         .reset_index())
tab["split"] = pd.Categorical(tab.split, ["train", "val", "test"], ordered=True)
tab = tab.sort_values(["split", "mode"]).rename(columns={"split": "Set", "mode": "Mode"})
print(tab.to_string(index=False))
U.save_table(tab, "Q_dataset_split",
             caption="Training, validation and test sets (one sample = vehicle record $\\times$ downstream stop).",
             label="tab:split", decimals=0, index=False)

# %% 7) Saving -----------------------------------------------------------------
U.save_work(ds, "05_dataset")
# History without the test day -- for M3 in script 07.
U.save_work(pool[pool.day.isin(POOL_DAYS)], "05_pool")
U.log("Done.")
