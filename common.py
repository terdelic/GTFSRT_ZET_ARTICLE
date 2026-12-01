"""
common.py -- helper functions shared by several scripts.

This module contains no analysis, only tools: reading GTFS tables from ZIP files,
time conversions, geometry (projection of points onto a route), metrics, and
saving of tables and figures.
"""
import re
import time
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config as C

_T0 = time.time()


# ---------------------------------------------------------------------------
# General
# ---------------------------------------------------------------------------
def ensure_dirs():
    """Create the folders for intermediate and final results if they do not exist."""
    for d in (C.WORK_DIR, C.TABLES_DIR, C.FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def log(msg: str):
    """Print a message with the time elapsed since the start of the script."""
    print(f"[{time.time() - _T0:7.1f} s] {msg}", flush=True)


def save_work(df: pd.DataFrame, name: str):
    """Save an intermediate result to work/<name>.parquet."""
    path = C.WORK_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    log(f"Saved: work/{name}.parquet  ({len(df):,} rows)")


def load_work(name: str, columns=None) -> pd.DataFrame:
    """Load an intermediate result from work/<name>.parquet (optionally only some columns)."""
    path = C.WORK_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run the previous script first.")
    return pd.read_parquet(path, columns=columns)


def to_local(epoch_s) -> pd.Series:
    """Unix time (s) -> local time in Zagreb (time-zone aware pandas datetime)."""
    return pd.to_datetime(pd.Series(epoch_s), unit="s", utc=True).dt.tz_convert(C.TIMEZONE)


def pct(x) -> float:
    """Share of True values in percent."""
    return 100.0 * float(np.mean(x))


# ---------------------------------------------------------------------------
# GTFS
# ---------------------------------------------------------------------------
_ID_COLS = {"trip_id", "route_id", "service_id", "shape_id", "stop_id", "block_id",
            "parent_station", "stop_code", "agency_id", "date", "start_date", "end_date",
            "feed_start_date", "feed_end_date", "feed_version"}


def gtfs_paths() -> dict:
    """All versions of the static GTFS feed: {label: path}. The label is the name of
    the ZIP file without the extension, e.g. 'tld-1071-202601090015'."""
    return {p.stem: p for p in C.GTFS_ZIPS}


def read_gtfs(name: str, feed: str, usecols=None) -> pd.DataFrame:
    """Read one GTFS table (e.g. 'trips') directly from the ZIP file of one version.

    feed = version label (name of the ZIP file without .zip). Identifiers and dates
    are read as strings, so that leading zeros and underscores are kept
    (e.g. '0_1_26820_268_10005'). If the table does not exist in the ZIP file
    (e.g. feed_info.txt), an empty table is returned."""
    with zipfile.ZipFile(gtfs_paths()[feed]) as z:
        if f"{name}.txt" not in z.namelist():
            return pd.DataFrame()
        with z.open(f"{name}.txt") as f:
            head = pd.read_csv(f, nrows=0)
        dtype = {c: str for c in head.columns if c in _ID_COLS}
        with z.open(f"{name}.txt") as f:
            return pd.read_csv(f, dtype=dtype, usecols=usecols)


def read_gtfs_multi(name: str, feeds, usecols=None) -> pd.DataFrame:
    """Read the same table from several GTFS versions and concatenate them.

    Adds the column 'feed' (version label). trip_id and shape_id receive the prefix
    '<feed>:', as the same identifier in two versions does not necessarily denote
    the same trip or shape. route_id and stop_id are kept (they are stable)."""
    parts = []
    for feed in feeds:
        d = read_gtfs(name, feed, usecols=usecols)
        for col in ("trip_id", "shape_id"):
            if col in d:
                d[col] = feed + ":" + d[col]
        parts.append(d.assign(feed=feed))
    return pd.concat(parts, ignore_index=True)


def active_services(feed: str) -> pd.DataFrame:
    """Pairs (service_id, date) on which a service is active -- from calendar.txt
    (days of the week between start_date and end_date) and calendar_dates.txt (exceptions)."""
    on = []
    cal = read_gtfs("calendar", feed)
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    for _, r in cal.iterrows():
        rng = pd.date_range(r.start_date, r.end_date, freq="D")
        flags = np.array([int(r[d]) for d in days])
        sel = rng[flags[rng.dayofweek] == 1]
        on.append(pd.DataFrame({"service_id": r.service_id, "date": sel.strftime("%Y%m%d")}))
    cd = read_gtfs("calendar_dates", feed)
    if len(cd):
        cd["exception_type"] = cd.exception_type.astype(int)
        on.append(cd.loc[cd.exception_type == 1, ["service_id", "date"]])
    on = pd.concat(on, ignore_index=True).drop_duplicates() if on else pd.DataFrame(columns=["service_id", "date"])
    if len(cd):
        off = cd.loc[cd.exception_type == 2, ["service_id", "date"]].assign(off=True)
        on = on.merge(off, on=["service_id", "date"], how="left")
        on = on[on["off"].isna()].drop(columns="off")
    return on


def gtfs_time_to_seconds(s: pd.Series) -> np.ndarray:
    """'25:13:00' -> 90780 s. GTFS times can be greater than 24:00 (trips after midnight)."""
    parts = s.str.split(":", expand=True).astype(int)
    return (parts[0] * 3600 + parts[1] * 60 + parts[2]).to_numpy()


def service_day_epoch(dates: pd.Series) -> pd.Series:
    """Unix time (s) from which the GTFS times of a given service day are counted.

    According to the GTFS specification, this is "noon minus 12 h" in local time,
    which keeps the times correct also on the days of the daylight saving time change."""
    tz = ZoneInfo(C.TIMEZONE)
    out = {}
    for d in dates.unique():
        noon = datetime.strptime(d, "%Y%m%d").replace(hour=12, tzinfo=tz)
        out[d] = noon.timestamp() - 12 * 3600
    return dates.map(out).astype(float)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
_R = 6_371_000.0
_LAT0 = np.radians(45.80)   # Zagreb -- local planar projection (distance error below 0.5 %)


def to_xy(lat, lon):
    """Geographic coordinates -> metres in a local plane (equirectangular projection)."""
    lat = np.radians(np.asarray(lat, dtype=float))
    lon = np.radians(np.asarray(lon, dtype=float))
    return _R * np.cos(_LAT0) * lon, _R * lat


def project_on_polyline(px, py, sx, sy, cum):
    """Project the points (px, py) onto ALL segments of a route.

    The route is a sequence of points (sx, sy); segment i goes from point i to
    point i+1, and cum[i] is the distance from the start of the route to point i (m).

    Returns two matrices of shape (number of points x number of segments):
      dist  -- distance of the point from the segment (m),
      along -- distance from the start of the route to the projection of the point (m).
    """
    ax, ay = sx[:-1], sy[:-1]
    vx, vy = sx[1:] - ax, sy[1:] - ay
    seg_len2 = np.maximum(vx ** 2 + vy ** 2, 1e-9)
    px = np.asarray(px)[:, None]
    py = np.asarray(py)[:, None]
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / seg_len2, 0.0, 1.0)
    dist = np.hypot(ax + t * vx - px, ay + t * vy - py)
    along = cum[:-1] + t * np.sqrt(seg_len2)
    return dist, along


# ---------------------------------------------------------------------------
# Metrics and horizon classes
# ---------------------------------------------------------------------------
def trimmed_mean(v: np.ndarray) -> float:
    """Trimmed mean "P20-P80" as in the application: the values are sorted, the
    smallest TRIM_LOW (20 %) and the largest 1-TRIM_HIGH (20 %) are removed, and the
    rest is averaged (same as scipy.stats.trim_mean(v, 0.2); never returns an empty set)."""
    v = np.sort(np.asarray(v, float))
    n = len(v)
    if n == 0:
        return np.nan
    lo = int(np.floor(C.TRIM_LOW * n + 1e-9))                 # +1e-9: protection against rounding (0.2*10 = 1.999...)
    hi = n - int(np.floor(round(1 - C.TRIM_HIGH, 9) * n + 1e-9))
    return float(v[lo:hi].mean())


def horizon_bin(y_seconds: pd.Series) -> pd.Categorical:
    """Assign the actual time to arrival to classes (0-2 min, 2-5 min, ...)."""
    return pd.cut(y_seconds, C.HORIZON_BINS_S, labels=C.HORIZON_LABELS,
                  include_lowest=True, right=True)


def metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    """Standard metrics for the time to arrival (all in seconds except percentages)."""
    y = np.asarray(y, float)
    e = np.asarray(yhat, float) - y
    ok = ~np.isnan(e)
    y, e = y[ok], e[ok]
    big = y > 120   # MAPE only for arrivals more than 2 min ahead (avoids division by small values)
    return {
        "N": int(ok.sum()),
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "MedAE": np.median(np.abs(e)),
        "Bias": np.mean(e),
        "Within60s_%": 100 * np.mean(np.abs(e) <= 60),
        "MAPE_%": 100 * np.mean(np.abs(e[big]) / y[big]),
    }


# ---------------------------------------------------------------------------
# Saving tables and figures
# ---------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, caption: str, label: str,
               decimals: int = 1, index: bool = True, wide=None):
    """Save a table as CSV and as LaTeX (booktabs, MDPI template).

    Tables with 7 or more columns are set over the full page width
    (MDPI: adjustwidth + \\fulllength)."""
    df.to_csv(C.TABLES_DIR / f"{name}.csv", index=index)
    d = df.reset_index() if index else df.copy()

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "--"
            return f"{v:,.{decimals}f}".replace(",", "\\,").replace("-", "$-$")   # proper minus sign
        if isinstance(v, (int, np.integer)):
            return f"{v:,}".replace(",", "\\,").replace("-", "$-$")
        s = str(v)
        s = re.sub(r"(?<!\\)([%&_#])", r"\\\1", s)          # % & _ # -> \% \& \_ \# (if not escaped yet)
        s = s.replace("<=", r"$\leq$").replace(">=", r"$\geq$").replace("+-", r"$\pm$")
        s = re.sub(r"(?<!\$)<(?!\$)", r"$<$", s).replace(">", r"$>$") if ("<" in s or ">" in s) else s
        s = re.sub(r"(?<![\d-])(\d{1,2})-(\d{1,2})(?![\d-])", r"\1--\2", s)   # 0-2 -> 0--2 (range), dates are kept
        return s

    cols = [fmt(c) for c in d.columns]
    wide = len(cols) >= 7 if wide is None else wide
    width = r"\fulllength" if wide else r"\textwidth"
    lines = [r"\begin{table}[H]",
             rf"\caption{{{caption}\label{{{label}}}}}"]
    if wide:
        lines.append(r"\begin{adjustwidth}{-\extralength}{0cm}")
    lines += [r"\small",
              r"\begin{tabularx}{" + width + "}{" + "l" + "C" * (len(cols) - 1) + "}",
              r"\toprule",
              " & ".join(rf"\textbf{{{c}}}" for c in cols) + r" \\",
              r"\midrule"]
    for _, row in d.iterrows():
        lines.append(" & ".join(fmt(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    if wide:
        lines.append(r"\end{adjustwidth}")
    lines.append(r"\end{table}")
    (C.TABLES_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Table saved: results/tables/{name}.csv / .tex")


def save_figure(fig, name: str):
    """Save a figure as PNG (preview) and PDF (LaTeX)."""
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(C.FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    log(f"Figure saved: results/figures/{name}.png / .pdf")
