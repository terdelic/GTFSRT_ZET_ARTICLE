# zet-gtfs-rt-eta

Processing of GTFS-RT data and arrival time prediction for the tram and bus network of Zagreb (ZET).

The repository contains the data processing and prediction methodology of the article:

> T. Erdelić, D. Knez, M. Erdelić, N. Mardešić. *Data Mining, Processing, and Storage of Large-Scale GTFS-RT Data for Real-Time Vehicle Arrival Time Prediction.* Urban Science, 2026.

The scripts take the GTFS-RT records collected by the real-time system (table `TripHistory`) and the
archived versions of the static GTFS feed. From these inputs, they:

1. link every record to the static feed version that was valid on its service day,
2. map-match the vehicle positions to the route geometry and reconstruct the observed stop arrivals,
3. evaluate the next stop and the delay published in the ZET GTFS-RT feed,
4. train and evaluate LightGBM and XGBoost models for arrival time prediction and compare them with the
   timetable, the GTFS-RT feed, and the historical estimator of the mobile application,
5. compute calibrated 80% prediction intervals (conformalized quantile regression), SHAP values,
   an ablation study, a Wilcoxon test, and computation times.

A video demonstration of the mobile application: https://www.youtube.com/watch?v=crGpP_DdGYM

## Repository structure

| File | Description |
|------|-------------|
| `config.py` | All paths and parameters (days, train/validation/test split, map matching, models) |
| `common.py` | Shared helper functions (GTFS reading, time zones, projection, metrics, tables, figures) |
| `01_prepare_data.py` | Loading and cleaning of the records, selection of the static GTFS version per day, service-day correction |
| `02_gtfs_geometry.py` | Route geometries in meters and joint placement of the stops on the route (Viterbi) |
| `03_map_matching.py` | Sequential map matching, position-based next stop, evaluation of the next stop reported in the feed |
| `04_ground_truth.py` | Reconstruction of the observed arrival times at the stops |
| `05_build_dataset.py` | Prediction samples, features, and historical baselines (leave-one-day-out) |
| `06_operator_analysis.py` | Accuracy of the timetable and of the arrival information derived from the GTFS-RT feed |
| `07_train_evaluate.py` | LightGBM, XGBoost, time-window baselines, Wilcoxon test, prediction intervals, SHAP, ablation, latency |
| `08_methods_figures.py` | Parameter tables, network map (OpenStreetMap basemap), and temporal coverage of the data |
| `run_all.py` | Runs all scripts in order |

The scripts are divided into `# %%` cells, so they can also be run cell by cell in VS Code or Jupyter.
Each script reads the intermediate results of the previous ones from the `work/` folder, so they have
to be run in order.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The `data/` folder has to contain the following files:

| File | Content |
|------|---------|
| `ZET_History.csv` or `ZET_History.zip` | Export of the `TripHistory` table collected by the real-time system; `;` separator, UTF-8. The analysed days (22–24 December 2025 and 12–16 January 2026) are set in `config.py` |
| `tld-1071-202512090129.zip` | Static GTFS feed of ZET, version 000381 (used for the December days) |
| `tld-1071-202601090015.zip` | Static GTFS feed of ZET, version 000382 (used for the January days) |

The static GTFS files are used as ZIP files (they do not have to be extracted). The archived versions
are also available in the Mobility Database: https://mobilitydatabase.org/feeds/gtfs/tld-1071.
The static and real-time feeds of ZET are published through the Croatian Open Data Portal under the
Open Licence of the Republic of Croatia.

**Note:** every ZIP file in `data/` other than `ZET_History.zip` is treated as a version of the static
GTFS feed. Script 01 selects, for each service day, the version that contains the trips of that day
(the selection is saved in `results/tables/Q_gtfs_versions`). A version can also be set manually with
`GTFS_FEED_FOR_DATE` in `config.py`.

Columns of `ZET_History.csv` used by the scripts:

| Column | Description |
|--------|-------------|
| `tripId`, `startDate`, `routeId` | Trip identifier, service date (`YYYYMMDD`), and route, as reported in the GTFS-RT feed |
| `stopId`, `stopSequence` | Next stop reported in the GTFS-RT feed |
| `departureDelay`, `arrivalDelay` | Delay reported in the GTFS-RT feed (s) |
| `latitude`, `longitude`, `timestamp` | GPS position of the vehicle and its Unix time (s) |
| `lastUpdated` | Local time (Europe/Zagreb) when the record was stored in the database |
| `routeDirection`, `vehicleDescription` | Direction (headsign) and vehicle description |
| `nextStopId`, `shapeSegment_nextStopId`, `shapeSegment_currentPosition` | Next stop and route segment of the vehicle determined by the real-time system |

## Running

```bash
python run_all.py        # all scripts 01 -> 08
python run_all.py 5      # from script 05 on (if 01-04 have already been run)
```

All parameters are set in `config.py`. Intermediate files are stored in `work/`, and the final tables
(CSV and LaTeX) and figures (PNG and PDF) in `results/tables/` and `results/figures/`. The prefix `R`
denotes the results, `Q` the quality checks of the individual processing steps, and `M` the description
of the data and the methodology.

Scripts 01–06 take a few minutes in total. Script 07 takes from about 20 min to more than 1 h,
depending on the computer (the ablation study takes the longest; it can be switched off with
`RUN_ABLATION = False`). At least 8 GB of RAM is recommended. Script 08 downloads the OpenStreetMap
tiles for the network map; without an internet connection, the map is drawn without the basemap.

## Main assumptions

* The observed arrival at a stop is the moment when the vehicle passes the point 30 m before the stop
  (`STOP_ARRIVAL_BUFFER_M`), obtained by linear interpolation between two records that are at most 180 s
  apart (`MAX_GAP_FOR_PASSAGE_S`).
* The prediction target is the observed arrival time minus the GPS time of the record (`timestamp`).
* Each service day is linked to the static GTFS version valid on that day (December: 000381,
  January: 000382).
* Delays equal to 32767/−32768 or larger than 3 h in absolute value are treated as invalid.
* Trips after midnight (24:xx in GTFS) that are reported with the calendar date are moved to the
  correct service day.
* The data are split chronologically: training 22–24 December 2025 and 12–14 January 2026,
  validation 15 January 2026, test 16 January 2026.
* The historical estimators (M2, M3) of a given day use only the history of the other days, and the
  test day is never part of the history.
* The day of the week is not used as a feature, as the test day is a Friday, and there is no Friday in
  the training set.

## Citation

If you use this code, please cite the article above (see also `CITATION.cff`).

## License

The code is released under the MIT License (see `LICENSE`).
