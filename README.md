# Same steps, different days

**Do days with the same number of steps look different in adults with lower and higher income?**

![At the same number of steps, lower-income days start later](paper/figures/same_steps.png)

At the same steps, age, sex and type of day, adults with lower income take 3.3 percentage points fewer of their steps before 9:00. The middle of their steps falls about 14 minutes later.

The report is in [`paper/same-steps.pdf`](paper/same-steps.pdf).

> **Exploratory stage.** These results use half of the people. The other half stays locked until the analysis plan is registered.

## Findings so far

- No clear difference in evening steps, the busiest half hour or the number of active spells.
- Flow matching, a generative method, makes days that a classifier can hardly tell from real ones (AUC 0.55). Functional principal component analysis does not (AUC 1.00) and misses planted differences in burstiness.
- For a few chosen summaries of the day, plain regression is as accurate as flow matching and much simpler.
- Work schedules are not in the data used, so the morning gap is not an effect of income itself.

## Reproduce

```powershell
conda env create -f environment.yml
conda activate same-steps
python tools/nhanes_to_parquet.py data
python src/run_all.py data --quick
python src/run_all.py data
```

`--quick` runs one simulation repetition as a test. Both runs need an NVIDIA GPU with about 4 GB of free memory for flow matching, and the full run takes hours. New results go to `results_new`, so the deposited ones stay untouched. See [`data/README.md`](data/README.md) for the data.

The registered analysis can be rehearsed on the exploration sample. It refuses the locked sample without the link of the published plan, [`PREREGISTRATION.md`](PREREGISTRATION.md):

```powershell
python src/confirm.py data --rehearsal --out results_new
```

To rebuild the report's tables and numbers from the deposited results, no data or GPU needed:

```powershell
python tools/make_tables.py
cd paper
latexmk -pdf same-steps.tex
```

## Contents

| Path | What it holds |
|---|---|
| `PREREGISTRATION.md` | The analysis plan, fixed before the locked data are opened |
| `src/sd_common.py` | Valid days, day summaries and the three methods |
| `src/explore.py` | Income differences with intervals; realism test |
| `src/simulate.py` | Known-answer simulation |
| `src/profiles.py` | Average day by income group |
| `src/confirm.py` | The registered analysis; locked until registration |
| `src/example_days.py`, `src/figure.py` | Made-up example days and the figure |
| `tools/nhanes_to_parquet.py` | Converts the PhysioNet files |
| `src/run_all.py` | Runs everything in order |
| `results/` | Result files behind every estimate in the report |
| `tools/make_tables.py` | Writes the report's tables and quoted estimates from `results/` |
| `paper/` | LaTeX source, bibliography and PDF |
| `data/README.md` | How to get the data |

## Citing and licence

See `CITATION.cff`. Code is under the MIT licence. The report, figure and result tables are under CC BY 4.0.
