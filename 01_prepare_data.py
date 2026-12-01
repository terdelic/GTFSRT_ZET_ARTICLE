"""
01_prepare_data.py -- loading and cleaning of the historical GTFS-RT records (TripHistory).

WHAT IT DOES
  1. Loads ZET_History.csv (export of the TripHistory table of the real-time system).
  2. Keeps only the days listed in config.ANALYSIS_DATES.
  3. For each day, selects the corresponding version of the static GTFS feed and
     links every tripId from GTFS-RT to a trip (trip_id) of that version.
  4. Removes invalid delays and duplicates.
  5. Computes the basic statistics of the dataset (table R1).

INPUT   data/ZET_History.csv, all versions of the static GTFS feed (data/*.zip)
OUTPUT  work/01_history.parquet
        results/tables/R1_dataset_summary.(csv|tex)
        results/tables/R1_cleaning_steps.(csv|tex)
        results/tables/Q_gtfs_versions.(csv|tex)

RUNTIME  ~1 min (most of the time is spent reading the ~390 MB CSV file).

USAGE
  - whole script:  python 01_prepare_data.py
  - or cell by cell in VS Code (Shift+Enter on the "# %%" blocks).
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
import zipfile

U.ensure_dirs()
steps = []          # number of records remaining after each cleaning step

# %% 1) Loading the CSV file ---------------------------------------------------
# The file uses ';' as the separator and starts with a BOM (hence 'utf-8-sig').
# Identifiers are read as strings; columns that are not needed (id, latitudeOLD,
# longitudeOLD) are not loaded at all to save memory.
U.log(f"Loading {C.HISTORY_CSV.name} ...")
USECOLS = ["tripId", "startDate", "routeId", "stopId", "stopSequence",
           "departureDelay", "arrivalDelay", "latitude", "longitude",
           "timestamp", "lastUpdated", "routeDirection", "vehicleDescription",
           "nextStopId", "shapeSegment_nextStopId", "shapeSegment_currentPosition"]
TEXT_COLS = {c: str for c in ["tripId", "startDate", "routeId", "stopId", "nextStopId",
                              "routeDirection", "vehicleDescription", "lastUpdated"]}
# The CSV is read directly from the ZIP file. The file inside the archive is the one
# whose name starts with "zet_history" (case-insensitive), e.g. ZEt_history.csv.
with zipfile.ZipFile(C.HISTORY_CSV) as zf:
    member = next(n for n in zf.namelist()
                  if Path(n).name.lower().startswith("zet_history") and not n.startswith("__MACOSX"))
    with zf.open(member) as f:
        raw = pd.read_csv(f, sep=";", encoding="utf-8-sig",
                          usecols=USECOLS, dtype=TEXT_COLS, low_memory=False)
U.log(f"Loaded {len(raw):,} records, {raw.startDate.nunique()} different service days.")

# Preview of the loaded records.
print(raw.head())

# %% 2) Selection of days and basic validity check -----------------------------
# Only the days listed in config.ANALYSIS_DATES are kept.
df = raw[raw.startDate.isin(C.ANALYSIS_DATES)].copy()
del raw
steps.append(("Records on analysed service days", len(df)))

# Records without GPS time, coordinates, or tripId cannot be used.
df = df.dropna(subset=["tripId", "timestamp", "latitude", "longitude"])
df = df[(df.latitude.between(45.0, 46.5)) & (df.longitude.between(15.0, 17.0))]
df["timestamp"] = df["timestamp"].astype("int64")
steps.append(("Records with valid timestamp and coordinates", len(df)))
U.log(f"After the selection of days and the coordinate check: {len(df):,} records.")

# %% 3) Selection of the static GTFS version for each day ----------------------
# Every few weeks, ZET publishes a new GTFS version in which the trips receive new
# identifiers (e.g., December 0_1_<block>_<route>_<n>, January 0_11_...).
# For each service day, the version (ZIP file in data/) is selected that:
#   1) contains the largest share of the tripIds of that day,
#   2) in case of a tie: whose calendar (calendar_dates.txt) covers the day --
#      some downloaded files contain the calendar only from the download date on,
#   3) in case of a further tie: the last one in alphabetical order (later download).
U.log(f"Static GTFS versions in the data/ folder: {len(C.GTFS_ZIPS)}")
feeds = {}
for feed in U.gtfs_paths():
    fi = U.read_gtfs("feed_info", feed)
    cd = U.read_gtfs("calendar_dates", feed, usecols=["date"])
    feeds[feed] = {"ids": set(U.read_gtfs("trips", feed, usecols=["trip_id"]).trip_id),
                   "version": fi.feed_version.iat[0] if "feed_version" in fi else "",
                   "cal_min": cd.date.min(), "cal_max": cd.date.max()}

day_trips = df.drop_duplicates(["startDate", "tripId"])
fm = []
for day, g in day_trips.groupby("startDate"):
    for feed, f in feeds.items():
        fm.append({"startDate": day, "feed": feed, "version": f["version"],
                   "match": 100 * g.tripId.isin(f["ids"]).mean(),
                   "covers": f["cal_min"] <= day <= f["cal_max"]})
fm = pd.DataFrame(fm)
print("Share of the tripIds of a day found in each GTFS version [%]:")
print(fm.pivot(index="startDate", columns="feed", values="match").round(1).to_string())
best = fm.sort_values(["startDate", "match", "covers", "feed"]).groupby("startDate").tail(1)
best = best.set_index("startDate")
for day, feed in C.GTFS_FEED_FOR_DATE.items():               # manual selection has priority
    if day in best.index:
        best.loc[day, ["feed", "version", "match", "covers"]] = \
            fm[(fm.startDate == day) & (fm.feed == feed)].iloc[0][["feed", "version", "match", "covers"]]
bad_days = best.index[best.match < C.MIN_FEED_MATCH_PCT]
if len(bad_days):
    print(f"WARNING: no suitable GTFS version for the days {list(bad_days)} -> they are removed.")
feed_of_day = best.loc[best.match >= C.MIN_FEED_MATCH_PCT, "feed"].to_dict()
used_feeds = sorted(set(feed_of_day.values()))
print("Selected versions:", feed_of_day)

df["feed"] = df.startDate.map(feed_of_day)
df = df[df.feed.notna()]

# %% 3b) Linking the GTFS-RT tripId -> static GTFS trip_id ---------------------
# In the combined trips table, every trip_id has the version prefix ('<feed>:0_11_...'),
# as the same identifier in two versions does not necessarily denote the same trip.
trips = U.read_gtfs_multi("trips", used_feeds,
                          usecols=["trip_id", "route_id", "direction_id", "shape_id", "service_id"])
routes = U.read_gtfs_multi("routes", used_feeds, usecols=["route_id", "route_type"])
trips = trips.merge(routes, on=["feed", "route_id"], how="left")
trips["mode"] = np.where(trips.route_type == 0, "tram", "bus")   # GTFS: 0 = tram, 3 = bus
gtfs_ids = set(trips.trip_id)
# For the fallback linking: '<feed>:<block>_<route>_<n>' -> trip_id (unique keys only)
trips["suffix_key"] = trips.feed + ":" + trips.trip_id.str.split(":", n=1).str[1].str.split("_", n=2).str[2]
uniq = trips[~trips.suffix_key.duplicated(keep=False)]
suffix_to_trip = dict(zip(uniq.suffix_key, uniq.trip_id))

ids = df[["feed", "tripId"]].drop_duplicates().reset_index(drop=True)
cand = ids.feed + ":" + ids.tripId                               # identifier as in the combined table
ids["gtfs_trip_id"] = cand.where(cand.isin(gtfs_ids))
ids["match_type"] = np.where(ids.gtfs_trip_id.notna(), "exact", "none")

if C.ALLOW_SUFFIX_TRIP_MATCH:
    need = ids.gtfs_trip_id.isna()
    key = ids.feed + ":" + ids.tripId.str.split("_", n=2).str[2]
    ids.loc[need, "gtfs_trip_id"] = key[need].map(suffix_to_trip)
    ids.loc[(ids.match_type == "none") & ids.gtfs_trip_id.notna(), "match_type"] = "suffix"
print(ids.match_type.value_counts().to_string())

df = df.merge(ids, on=["feed", "tripId"], how="left")
df["matched"] = df.gtfs_trip_id.notna()

# Share of linked trips per day -- used in table R1.
_u = df.drop_duplicates(["startDate", "tripId"])
trip_match_by_day = _u.groupby("startDate").matched.mean() * 100
trip_match_all = _u.matched.mean() * 100

df = df[df.matched].drop(columns="matched")
df = df.merge(trips[["trip_id", "route_id", "direction_id", "shape_id", "service_id", "mode"]],
              left_on="gtfs_trip_id", right_on="trip_id", how="left").drop(columns="trip_id")
steps.append(("Records whose trip exists in the static GTFS", len(df)))
U.log(f"Linked to GTFS: {len(df):,} records.")

# %% 4) Check of the linking ---------------------------------------------------
# If the linking is correct, the pair (stopId, stopSequence) from GTFS-RT must
# exist in stop_times.txt of the linked trip, and the route must be the same.
st = U.read_gtfs_multi("stop_times", used_feeds,
                       usecols=["trip_id", "stop_id", "stop_sequence", "arrival_time", "departure_time"])
chk = df[["gtfs_trip_id", "stopId", "stopSequence", "match_type", "routeId", "route_id"]].dropna()
chk = chk.astype({"stopSequence": "int64"})
chk = chk.merge(st[["trip_id", "stop_id", "stop_sequence"]]
                  .rename(columns={"trip_id": "gtfs_trip_id", "stop_id": "stopId",
                                   "stop_sequence": "stopSequence"}).assign(found=True),
                on=["gtfs_trip_id", "stopId", "stopSequence"], how="left")
chk["found"] = chk["found"].notna()
chk["same_route"] = chk.routeId == chk.route_id
consistency = chk.groupby("match_type")[["found", "same_route"]].mean() * 100
print("Agreement of (stopId, stopSequence) and route with GTFS [%]:")
print(consistency.round(2).to_string())
if (consistency["found"] < 95).any():
    print("WARNING: the linking is not reliable -- check the selection of the GTFS version!")
del chk

# %% 4b) Service day and time window of the trip -------------------------------
# GTFS times of trips after midnight are written as 24:xx, 25:xx, ... and belong
# to the PREVIOUS service day. In the ZET feed, such trips sometimes have the
# startDate of the calendar day (e.g., 20251224 for a trip at 24:10 on 20251223).
# Therefore, the service day (serviceDate) is verified: if the GPS time is ~24 h
# away from the scheduled time, the service day is shifted by one day.
span = st.groupby("trip_id").agg(first=("departure_time", "min"), last=("arrival_time", "max"))
span["first_s"] = U.gtfs_time_to_seconds(span["first"])
span["last_s"] = U.gtfs_time_to_seconds(span["last"])
df = df.merge(span[["first_s", "last_s"]], left_on="gtfs_trip_id", right_index=True, how="left")
df["tripKey"] = df.tripId + "|" + df.startDate            # trip key = tripId + date
sde0 = U.service_day_epoch(df.startDate)
t_med = df.groupby("tripKey").timestamp.transform("median")
shift = np.round((t_med - sde0 - (df.first_s + df.last_s) / 2) / 86400).astype(int)
print("Shift of the service day (number of trips):",
      df.assign(day_shift=shift).drop_duplicates("tripKey")["day_shift"].value_counts().to_dict())
service = pd.to_datetime(df.startDate, format="%Y%m%d") + pd.to_timedelta(shift, unit="D")
df["serviceDate"] = service.dt.strftime("%Y%m%d")
df["sde"] = U.service_day_epoch(df.serviceDate)          # Unix time of the start of the service day

# Additional check: is the service (service_id) of the trip active on the service
# day according to the calendar of the selected GTFS version? ~100 % is expected.
act = pd.concat([U.active_services(f).assign(feed=f) for f in used_feeds], ignore_index=True)
act = act.rename(columns={"date": "serviceDate"}).assign(service_active=True)
tk = df.drop_duplicates("tripKey")[["tripKey", "startDate", "feed", "service_id", "serviceDate"]]
tk = tk.merge(act, on=["feed", "service_id", "serviceDate"], how="left")
tk["service_active"] = tk.service_active.notna()
print("Trips whose service is active on the service day [%]:",
      tk.groupby("startDate").service_active.mean().mul(100).round(1).to_dict())

# Records outside the scheduled trip duration +- TRIP_WINDOW_S (vehicle not logged
# off, logged on too early, etc.) do not describe the trip -> they are removed.
tod = df.timestamp - df.sde
inside = (tod >= df.first_s - C.TRIP_WINDOW_S) & (tod <= df.last_s + C.TRIP_WINDOW_S)
df = df[inside].drop(columns=["first_s", "last_s"])
steps.append((f"Records within the scheduled trip time window (+-{C.TRIP_WINDOW_S // 3600} h)", len(df)))
U.log(f"Within the time window of the trip: {len(df):,} records.")
del st

# Table: which GTFS version was used for which day.
qv = best.loc[list(feed_of_day)].reset_index()
qv = qv.merge(tk.groupby("startDate").service_active.mean().mul(100).rename("active").reset_index(),
              on="startDate", how="left")
qv = pd.DataFrame({"Date": qv.startDate.str[:4] + "-" + qv.startDate.str[4:6] + "-" + qv.startDate.str[6:],
                   "GTFS file": qv.feed, "Feed version": qv.version,
                   "Trips found in feed (%)": qv.match.astype(float),
                   "Service active on date (%)": qv.active})
print(qv.to_string(index=False))
U.save_table(qv, "Q_gtfs_versions",
             caption="Static GTFS version used for each analysed service day.",
             label="tab:gtfs_versions", decimals=1, index=False)

# %% 5) Delays, publication lag, and duplicates -------------------------------
# Delay from the feed: departureDelay (if missing, arrivalDelay).
# The values 32767/-32768 and |delay| > MAX_ABS_DELAY_S are error markers -> NaN.
for col in ["departureDelay", "arrivalDelay"]:
    bad = df[col].isin(C.DELAY_SENTINELS) | (df[col].abs() > C.MAX_ABS_DELAY_S)
    df.loc[bad, col] = np.nan
df["feed_delay"] = df.departureDelay.fillna(df.arrivalDelay).astype("float32")

# lastUpdated is the local time (Zagreb) at which the record was stored in the
# database, and timestamp is the Unix time of the GPS position. Difference = storage lag.
lu = pd.to_datetime(df.lastUpdated, format="%Y-%m-%d %H:%M:%S", errors="coerce")
lu = lu.dt.tz_localize(C.TIMEZONE, ambiguous="NaT", nonexistent="NaT")
df["lastUpdated_s"] = (lu - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
df["lag_s"] = (df.lastUpdated_s - df.timestamp).astype("float32")

# If several records have the same GPS time, the last stored record is kept.
df = df.sort_values(["tripKey", "timestamp", "lastUpdated_s"])
df = df.drop_duplicates(["tripKey", "timestamp"], keep="last")
steps.append(("After removing duplicate GPS timestamps", len(df)))
U.log(f"After removing duplicates: {len(df):,} records, {df.tripKey.nunique():,} trips.")

# %% 6) Table R1 -- description of the dataset ---------------------------------
df["dt"] = df.groupby("tripKey").timestamp.diff()      # time between consecutive records of the same trip
rows = []
for d, g in df.groupby("startDate"):
    rows.append({
        "Date": f"{d[:4]}-{d[4:6]}-{d[6:]}",
        "Records": len(g),
        "Trips (tram)": g.loc[g["mode"] == "tram", "tripKey"].nunique(),
        "Trips (bus)": g.loc[g["mode"] == "bus", "tripKey"].nunique(),
        "Routes": g.route_id.nunique(),
        "Matched trips (%)": trip_match_by_day.get(d, np.nan),
        "Median interval (s)": g.dt.median(),
        "Median lag (s)": g.lag_s.median(),
    })
r1 = pd.DataFrame(rows)
total = {"Date": "Total",
         "Records": r1.Records.sum(), "Trips (tram)": r1["Trips (tram)"].sum(),
         "Trips (bus)": r1["Trips (bus)"].sum(), "Routes": df.route_id.nunique(),
         "Matched trips (%)": trip_match_all,
         "Median interval (s)": df.dt.median(), "Median lag (s)": df.lag_s.median()}
r1 = pd.concat([r1, pd.DataFrame([total])], ignore_index=True)
print(r1.to_string(index=False))
U.save_table(r1, "R1_dataset_summary",
             caption="Overview of the collected GTFS-RT records (TripHistory) used in the analysis.",
             label="tab:dataset", decimals=1, index=False)

r1b = pd.DataFrame(steps, columns=["Processing step", "Records"])
r1b["Share of raw (%)"] = 100 * r1b.Records / r1b.Records.iloc[0]
print(r1b.to_string(index=False))
U.save_table(r1b, "R1_cleaning_steps",
             caption="Number of records retained after each data preparation step.",
             label="tab:cleaning", decimals=1, index=False)

# %% 7) Saving -----------------------------------------------------------------
out = df[["tripKey", "startDate", "serviceDate", "sde", "feed", "tripId", "gtfs_trip_id", "match_type",
          "route_id", "direction_id", "shape_id", "mode", "routeDirection",
          "timestamp", "lag_s", "latitude", "longitude",
          "stopId", "stopSequence", "feed_delay",
          "nextStopId", "shapeSegment_nextStopId", "shapeSegment_currentPosition"]].copy()
out = out.rename(columns={"shapeSegment_nextStopId": "seg_next",
                          "shapeSegment_currentPosition": "seg_cur"})
out["direction_id"] = out.direction_id.astype("int8")
U.save_work(out, "01_history")
U.log("Done.")
