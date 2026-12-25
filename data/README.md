# Data

Nothing in this folder is part of the repository. Four public files are needed:

| File | Source | SHA-256 |
|---|---|---|
| `nhanes_1440_scrfsteps.csv.xz` | [PhysioNet, minute-level step counts, version 1.0.2](https://physionet.org/content/minute-level-step-count-nhanes/1.0.2/), folder `csv` | `beca8d02e81f2dbcbecd2e77a444ac354199803444d869259d0fa4784d9014ce` |
| `nhanes_1440_PAXPREDM.csv.xz` | same | `073f9df54185f411e86a062cabf55b497870e77d85b3d68c697d62491ae122cf` |
| `DEMO_G.xpt` | [CDC, NHANES 2011-2012 demographics](https://wwwn.cdc.gov/nchs/nhanes/) | `eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d` |
| `DEMO_H.xpt` | CDC, NHANES 2013-2014 demographics | `f8f0cbb3085a323d4cde22349b164878fea1e64dbc404e65b5815c7816b547d7` |

PhysioNet lists a newer version, 1.0.3. The report used 1.0.2, so choose that one to get the same numbers.

Put the files here, then convert the two step files once:

```powershell
python tools/nhanes_to_parquet.py data
```

The PhysioNet files are under CC0. NHANES asks users not to try to identify participants.
