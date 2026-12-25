"""Rebuilds every result and figure.

    python src/run_all.py data --quick     (test: 1 repetition, a few minutes, results in results_quick)
    python src/run_all.py data             (full run, needs an NVIDIA GPU; results in results_new)
"""
import argparse
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
data = a.data.resolve()
out = SRC.parent / ("results_quick" if a.quick else "results_new")
out.mkdir(exist_ok=True)


def run(script, *args):
    print(f"\n== {script}", flush=True)
    code = subprocess.run([sys.executable, str(SRC / script), *map(str, args)]).returncode
    if code:
        raise SystemExit(f"{script} stopped (code {code}); see the message above.")


run("profiles.py", data, out / "profiles.csv", out / "shape_sd.csv")
run("simulate.py", data, out / "simulation_results.csv", "--reps", 1 if a.quick else 20)
if not a.quick:
    run("explore.py", data, out / "exploration_table.csv", out / "fidelity.csv")
    run("example_days.py", data, out / "example_days.csv")
    run("figure.py", out, out / "same_steps.png")
print(f"\nDone. Results are in {out}")
