"""
08_methods_figures.py -- figures and tables describing the data and the methodology.

WHAT IT DOES
  1. Builds two parameter tables from config.py (the values are always the same as
     those used to run the code):
       - M_processing_parameters  (data preparation, map matching, samples, baselines)
       - M_model_parameters       (hyperparameters of LightGBM, XGBoost, and the quantile models)
  2. Draws the network map: shapes (GTFS shapes) and stops of the analysed trips on an
     OpenStreetMap basemap (the tiles are downloaded and cached in work/osm_tiles/)
       - M_network_map
  3. Draws the temporal coverage of the data:
       (a) number of records per hour and service day,
       (b) time between consecutive records of the same trip and storage delay
       - M_data_coverage

INPUT   config.py; work/01_history.parquet, work/02_shapes.parquet, work/02_trip_stops.parquet
        (scripts 01 and 02 must be run first)
OUTPUT  results/tables/M_processing_parameters.(csv|tex)
        results/tables/M_model_parameters.(csv|tex)
        results/figures/M_network_map.(png|pdf)
        results/figures/M_data_coverage.(png|pdf)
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

# Same colors as in the other figures.
COL_TRAM, COL_BUS = "#c0504d", "#4f81bd"


def write_latex_table(rows, header, colspec, name, caption, label):
    """Save the table as CSV and LaTeX. The cell text is NOT escaped, so the cells
    can contain LaTeX (e.g., math symbols such as $d_{\\max}$)."""
    pd.DataFrame(rows, columns=header).to_csv(C.TABLES_DIR / f"{name}.csv", index=False)
    lines = [r"\begin{table}[H]",
             rf"\caption{{{caption}\label{{{label}}}}}",
             r"\small",
             r"\begin{tabularx}{\textwidth}{" + colspec + "}",
             r"\toprule",
             " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\",
             r"\midrule"]
    prev_group = None
    for r in rows:
        r = list(r)
        if r[0] == prev_group:          # the group is written only in its first row
            r[0] = ""
        elif prev_group is not None:
            lines.append(r"\midrule")
        prev_group = r[0] if r[0] else prev_group
        lines.append(" & ".join(str(x) for x in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    (C.TABLES_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    U.log(f"Table saved: results/tables/{name}.csv / .tex")


def num(x):
    """Number with a thin space as the thousands separator (LaTeX: \\,)."""
    return f"{x:,}".replace(",", r"\,")


# %% 1) Table of processing parameters (from config.py) ------------------------
# Note: 50 m is the default value of the argument cand_margin_m in 02_gtfs_geometry.py.
proc = [
    ("Data preparation", "Records kept around the scheduled trip duration", "",
     f"$\\pm${C.TRIP_WINDOW_S / 3600:g}~h"),
    ("Data preparation", "Max. absolute reported delay", "", f"{C.MAX_ABS_DELAY_S / 3600:g}~h"),
    ("Stop positions", "Candidate margin for stop-to-route distance", "", "50~m"),
    ("Map matching", "Max. distance between vehicle and route", "$d_{\\max}$", f"{C.MAX_OFF_ROUTE_M}~m"),
    ("Map matching", "Tolerated backward movement", "$\\Delta_b$", f"{C.BACKWARD_TOL_M}~m"),
    ("Map matching", "Max. vehicle speed", "$v_{\\max}$",
     f"{C.MAX_SPEED_MS:g}~m/s ({C.MAX_SPEED_MS * 3.6:g}~km/h)"),
    ("Map matching", "Additional search margin", "$\\Delta_m$", f"{C.SEARCH_MARGIN_M}~m"),
    ("Map matching", "Min. matched records per trip", "", f"{C.MIN_POINTS_PER_TRIP}"),
    ("Arrival times", "Distance of the arrival point before the stop", "$\\delta$",
     f"{C.STOP_ARRIVAL_BUFFER_M}~m"),
    ("Arrival times", "Max. time between records bracketing an arrival", "$\\Delta t_{\\max}$",
     f"{C.MAX_GAP_FOR_PASSAGE_S}~s"),
    ("Samples", "Number of downstream stops", "$K$", f"{C.MAX_STOPS_AHEAD}"),
    ("Samples", "Max. prediction horizon", "$H$", f"{C.MAX_HORIZON_S / 60:g}~min"),
    ("Samples", "Min. distance from the first stop", "", f"{C.MIN_DIST_FROM_FIRST_STOP_M}~m"),
    ("Samples", "Share of records used for model samples", "", f"{C.OBS_SAMPLE_FRAC * 100:g}\\%"),
    ("Samples", "Window for the current speed", "", f"{C.SPEED_WINDOW_S}~s"),
    ("Samples", "Max. age of the preceding-vehicle arrival", "", f"{C.LEADER_MAX_AGE_S / 60:g}~min"),
    ("Baselines", "Trimming of historical travel times (M2, M3)", "",
     f"P{C.TRIM_LOW * 100:g}--P{C.TRIM_HIGH * 100:g}"),
    ("Baselines", "Time-of-day windows (M3)", "",
     ", ".join(f"$\\pm${w}~min" for w in C.TIME_WINDOWS_MIN)),
    ("Baselines", "Test samples used for M3", "", num(C.M3_EVAL_ROWS)),
    ("Intervals", "Miscoverage level (nominal coverage)", "$\\alpha$",
     f"{C.INTERVAL_ALPHA:g} ({(1 - C.INTERVAL_ALPHA) * 100:g}\\%)"),
]
if C.MAX_TRAIN_ROWS:   # None = all training samples are used, so the row is not needed
    i = [r[1] for r in proc].index("Max. age of the preceding-vehicle arrival") + 1
    proc.insert(i, ("Samples", "Max. number of training samples", "", num(C.MAX_TRAIN_ROWS)))
write_latex_table(proc, ["Stage", "Parameter", "Symbol", "Value"], "lLcl",
                  "M_processing_parameters",
                  "Parameters of the data preparation, trajectory reconstruction, and prediction methodology.",
                  "tab:parameters")

# %% 2) Table of model hyperparameters (from config.py) -----------------------
L = C.LGB_PARAMS
X = C.XGB_PARAMS
lo, hi = C.INTERVAL_ALPHA / 2, 1 - C.INTERVAL_ALPHA / 2
model = [
    ("LightGBM", "Objective", "absolute error (L1)"),
    ("LightGBM", "Learning rate", f"{L['learning_rate']:g}"),
    ("LightGBM", "Max. number of leaves", f"{L['num_leaves']}"),
    ("LightGBM", "Min. samples per leaf", f"{L['min_data_in_leaf']}"),
    ("LightGBM", "Feature / sample fraction per tree", f"{L['feature_fraction']:g} / {L['bagging_fraction']:g}"),
    ("LightGBM", "L2 regularisation", f"{L['lambda_l2']:g}"),
    ("LightGBM", "Max. trees (early stopping rounds)", f"{num(C.LGB_MAX_ROUNDS)} ({C.LGB_EARLY_STOP})"),
    ("XGBoost", "Objective", "absolute error"),
    ("XGBoost", "Learning rate", f"{X['learning_rate']:g}"),
    ("XGBoost", "Max. tree depth", f"{X['max_depth']}"),
    ("XGBoost", "Min. child weight", f"{X['min_child_weight']}"),
    ("XGBoost", "Feature / sample fraction per tree", f"{X['colsample_bytree']:g} / {X['subsample']:g}"),
    ("XGBoost", "Tree construction", "histogram-based"),
    ("XGBoost", "Max. trees (early stopping rounds)", f"{num(C.XGB_MAX_ROUNDS)} ({C.XGB_EARLY_STOP})"),
    ("Quantile LightGBM", "Objective", f"quantile loss ($q = {lo:g}$ and $q = {hi:g}$)"),
    ("Quantile LightGBM", "Other hyperparameters", "as LightGBM"),
    ("Quantile LightGBM", "Max. trees (early stopping rounds)", f"{num(C.QUANTILE_MAX_ROUNDS)} ({C.LGB_EARLY_STOP})"),
]
if C.RUN_MLP:   # the neural network is listed only if it is enabled
    model += [("MLP", "Hidden layers", " $\\times$ ".join(str(h) for h in C.MLP_HIDDEN)),
              ("MLP", "Max. epochs", f"{C.MLP_MAX_ITER} (early stopping)"),
              ("MLP", "Training samples", num(C.MLP_TRAIN_ROWS))]
write_latex_table(model, ["Model", "Hyperparameter", "Value"], "llL",
                  "M_model_parameters",
                  "Hyperparameters of the machine learning models.",
                  "tab:hyperparameters")

# %% 3) Network map on an OpenStreetMap basemap --------------------------------
# The basemap tiles are downloaded and cached in work/osm_tiles/, so they are not
# downloaded again on subsequent runs. The OSM tile usage policy requires the
# attribution "© OpenStreetMap contributors" on the figure.
# Without an internet connection, the map is drawn without the basemap.
import io
import math
import time
import urllib.request

from PIL import Image

USE_OSM_BASEMAP = True    # False -> map without the basemap
OSM_GRAYSCALE = True      # True -> grayscale basemap (the routes stand out better)
OSM_LIGHTEN = 0.35        # 0 = original basemap colors, 1 = completely white
OSM_MAX_ZOOM = 13         # maximum zoom level (higher = sharper, but more tiles)
OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_USER_AGENT = "ZET-ETA-research-figures/1.0 (academic research, University of Zagreb)"
R_MERC = 6378137.0        # Earth radius used in the Web Mercator projection


def xy_to_lonlat(x, y):
    """Inverse of common.to_xy: local meters -> longitude and latitude (degrees)."""
    lat0 = getattr(U, "_LAT0", np.radians(45.80))
    R = getattr(U, "_R", 6_371_000.0)
    return (np.degrees(np.asarray(x, float) / (R * np.cos(lat0))),
            np.degrees(np.asarray(y, float) / R))


def lonlat_to_merc(lon, lat):
    """Geographic coordinates -> Web Mercator (meters), the projection of the OSM tiles."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return R_MERC * lon, R_MERC * np.log(np.tan(np.pi / 4 + lat / 2))


def fetch_tile(z, x, y):
    """Return one OSM tile (256 x 256 px); it is downloaded only if not cached."""
    cache = C.WORK_DIR / "osm_tiles" / f"{z}_{x}_{y}.png"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(OSM_TILE_URL.format(z=z, x=x, y=y),
                                     headers={"User-Agent": OSM_USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as r:
            cache.write_bytes(r.read())
        time.sleep(0.2)           # pause between requests to the tile server
    return Image.open(cache).convert("RGB")


def osm_basemap(xmin, xmax, ymin, ymax, min_px=2000):
    """Compose the basemap for a rectangle in Web Mercator meters. Returns (image, extent)."""
    world = 2 * math.pi * R_MERC
    # zoom level: the smallest one for which the image is at least min_px pixels wide
    z = min(OSM_MAX_ZOOM, max(1, math.ceil(math.log2(min_px * world / (256 * (xmax - xmin))))))
    n = 2 ** z
    tx0 = int((xmin + world / 2) / world * n)
    tx1 = int((xmax + world / 2) / world * n)
    ty0 = int((world / 2 - ymax) / world * n)      # tile y increases towards the south
    ty1 = int((world / 2 - ymin) / world * n)
    U.log(f"OSM basemap: zoom {z}, {(tx1 - tx0 + 1) * (ty1 - ty0 + 1)} tiles")
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            img.paste(fetch_tile(z, tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    if OSM_GRAYSCALE:
        img = img.convert("L").convert("RGB")
    if OSM_LIGHTEN > 0:
        img = Image.blend(img, Image.new("RGB", img.size, "white"), OSM_LIGHTEN)
    tile = world / n
    extent = (tx0 * tile - world / 2, (tx1 + 1) * tile - world / 2,
              world / 2 - (ty1 + 1) * tile, world / 2 - ty0 * tile)
    return img, extent


shapes = U.load_work("02_shapes")
ts = U.load_work("02_trip_stops", columns=["trip_id", "shape_id", "mode", "route_id",
                                           "stop_id", "stop_along_m"])
# The same shape can exist in two GTFS versions (prefix '<version>:') -> it is drawn once.
shapes["raw_shape"] = shapes.shape_id.str.split(":", n=1).str[-1]
first_version = shapes.drop_duplicates("raw_shape")[["raw_shape", "shape_id"]]
shapes = shapes[shapes.shape_id.isin(first_version.shape_id)].copy()
shape_mode = ts.drop_duplicates("shape_id").set_index("shape_id")["mode"]
shapes["mode"] = shapes.shape_id.map(shape_mode)

# Stop positions: interpolation along the shape (stops were placed on the shape in script 02).
cum_by_shape = {sid: g for sid, g in shapes.groupby("shape_id")}
st = ts[ts.shape_id.isin(cum_by_shape)].drop_duplicates("stop_id")
sx = np.empty(len(st))
sy = np.empty(len(st))
for i, (sid, s_al) in enumerate(zip(st.shape_id, st.stop_along_m)):
    g = cum_by_shape[sid]
    sx[i] = np.interp(s_al, g.cum, g.x)
    sy[i] = np.interp(s_al, g.cum, g.y)

# Local meters -> geographic coordinates -> Web Mercator (coordinates of the OSM basemap).
shapes["X"], shapes["Y"] = lonlat_to_merc(*xy_to_lonlat(shapes.x, shapes.y))
SX, SY = lonlat_to_merc(*xy_to_lonlat(sx, sy))
n_routes = ts.drop_duplicates("route_id").groupby("mode").size()

# Map extent: all shapes + 4 % margin.
pad_x = 0.04 * (shapes.X.max() - shapes.X.min())
pad_y = 0.04 * (shapes.Y.max() - shapes.Y.min())
xmin, xmax = shapes.X.min() - pad_x, shapes.X.max() + pad_x
ymin, ymax = shapes.Y.min() - pad_y, shapes.Y.max() + pad_y

fig, ax = plt.subplots(figsize=(8, 8 * (ymax - ymin) / (xmax - xmin)))
if USE_OSM_BASEMAP:
    try:
        img, extent = osm_basemap(xmin, xmax, ymin, ymax)
        ax.imshow(img, extent=extent, origin="upper", interpolation="lanczos", zorder=0)
    except Exception as e:                       # e.g., no internet connection
        U.log(f"WARNING: OSM basemap could not be downloaded ({e}) -- map without the basemap.")
        USE_OSM_BASEMAP = False
for mode, color, lw, z in [("bus", COL_BUS, 0.9, 2), ("tram", COL_TRAM, 1.9, 3)]:
    for _, g in shapes[shapes["mode"] == mode].groupby("shape_id"):
        ax.plot(g.X, g.Y, color=color, lw=lw, alpha=0.9, zorder=z, solid_capstyle="round")
    ax.plot([], [], color=color, lw=2.5,
            label=f"{'Tram' if mode == 'tram' else 'Bus'} routes ({n_routes.get(mode, 0)})")
ax.scatter(SX, SY, s=4, color="0.15", zorder=4, label=f"Stops ({len(st)})")
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
# 2 km scale bar. In Web Mercator, 1 m on the ground = 1/cos(latitude) m on the map.
lat_c = np.radians(xy_to_lonlat(0, shapes.y.mean())[1])
bar = 2000 / np.cos(lat_c)
bx, by = xmin + 0.04 * (xmax - xmin), ymin + 0.05 * (ymax - ymin)
ax.plot([bx, bx + bar], [by, by], color="k", lw=3, zorder=5, solid_capstyle="butt")
ax.text(bx + bar / 2, by + 0.012 * (ymax - ymin), "2 km", ha="center", va="bottom", fontsize=9,
        zorder=5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
ax.annotate("N", xy=(xmax - 0.05 * (xmax - xmin), ymax - 0.04 * (ymax - ymin)),
            xytext=(xmax - 0.05 * (xmax - xmin), ymax - 0.12 * (ymax - ymin)),
            arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5), ha="center", va="center",
            fontsize=11, fontweight="bold", zorder=5)
ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.9, edgecolor="0.6")
if USE_OSM_BASEMAP:
    ax.text(0.995, 0.005, "© OpenStreetMap contributors", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
U.save_figure(fig, "M_network_map")

# %% 4) Temporal coverage of the data -----------------------------------------
h = U.load_work("01_history", columns=["tripKey", "startDate", "mode", "timestamp", "lag_s"])
lt = U.to_local(h.timestamp.to_numpy())
h["hour"] = lt.dt.hour.to_numpy()
days = sorted(h.startDate.unique())
counts = (h.groupby(["startDate", "hour"]).size().unstack(fill_value=0)
            .reindex(index=days, columns=range(24), fill_value=0))
h = h.sort_values(["tripKey", "timestamp"])
h["dt"] = h.groupby("tripKey").timestamp.diff()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.45, 1]})
ax = axes[0]
im = ax.imshow(counts.to_numpy() / 1000, aspect="auto", cmap="Blues", interpolation="nearest")
ax.set_yticks(range(len(days)), [f"{d[6:]}.{d[4:6]}.{d[:4]}" for d in days])
ax.set_xticks(range(0, 24, 2), [str(x) for x in range(0, 24, 2)])
ax.set_xlabel("Hour of day (local time)")
ax.set_title("(a)", loc="left", fontweight="bold")
fig.colorbar(im, ax=ax, label="Records (thousands)", fraction=0.046, pad=0.03)

ax = axes[1]
bins = np.arange(0, 61, 1)
for mode, color in [("tram", COL_TRAM), ("bus", COL_BUS)]:
    v = h.loc[h["mode"] == mode, "dt"].dropna()
    ax.hist(v[v <= 60], bins=bins, histtype="step", lw=1.6, color=color, density=True,
            label=f"Time between records ({mode}), median {v.median():.0f} s")
lag = h.lag_s.dropna()
ax.hist(lag[(lag >= 0) & (lag <= 60)], bins=bins, histtype="step", lw=1.6, color="0.3", ls="--",
        density=True, label=f"Storage delay, median {lag.median():.0f} s")
ax.set_xlim(0, 60)
ax.set_xlabel("Seconds (values above 60 s not shown)")
ax.set_ylabel("Density")
ax.set_title("(b)", loc="left", fontweight="bold")
ax.legend(fontsize=8, frameon=False)
U.save_figure(fig, "M_data_coverage")
U.log("Done.")
