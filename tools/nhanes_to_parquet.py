"""Converts the two PhysioNet files to the Parquet layout that the scripts read. Needs about 8 GB of memory.

    python tools/nhanes_to_parquet.py data
"""
import sys
from pathlib import Path

import pandas as pd

folder = Path(sys.argv[1])
for name in ("scrfsteps", "PAXPREDM"):
    parts = [c.astype({k: "float32" for k in c.columns[3:]}) for c in pd.read_csv(folder / f"nhanes_1440_{name}.csv.xz", chunksize=20000)]
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(folder / f"{name}.parquet", index=False)
    print(name, len(t), "days")
