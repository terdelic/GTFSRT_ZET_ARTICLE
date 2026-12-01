"""
run_all.py -- runs the whole pipeline in order (01 -> 08).

    python run_all.py        # all scripts
    python run_all.py 5      # from script 05 on (if 01-04 have already been run)

Each script is run as a separate process, so that the memory is released between
the steps. If a script fails, the pipeline is stopped.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "01_prepare_data.py",
    "02_gtfs_geometry.py",
    "03_map_matching.py",
    "04_ground_truth.py",
    "05_build_dataset.py",
    "06_operator_analysis.py",
    "07_train_evaluate.py",
    "08_methods_figures.py",
]

first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
t_all = time.time()
for name in SCRIPTS:
    if int(name[:2]) < first:
        continue
    print("\n" + "=" * 78 + f"\n>>> {name}\n" + "=" * 78, flush=True)
    t0 = time.time()
    res = subprocess.run([sys.executable, str(ROOT / name)], cwd=ROOT)
    if res.returncode != 0:
        sys.exit(f"\nERROR in {name} (exit code {res.returncode}) -- pipeline stopped.")
    print(f">>> {name} finished in {time.time() - t0:.0f} s", flush=True)
print(f"\nAll done in {(time.time() - t_all) / 60:.1f} min. The results are in the results/ folder.")
