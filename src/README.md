# Phase 3 trip prediction

Phase 3 uses sampled New York City for-hire trips to predict pickup wait in minutes and the driver pay rate for trips starting in each pickup zone in the next hour.

## Current pipeline

The pipeline prepares trip records for training and evaluation. It puts completed trips into chronological splits using local drop-off time. Training ends before June 1, 2026, validation runs through July 31, and test starts August 1. Both cutoffs are in `code/config.py`. Trips without a valid drop-off time stay in the full dataset.

The merge and split write `merged_all.parquet` and the three raw splits. `main.py` sends `merged_train.parquet` through standardization, feature engineering, and preembedding, then runs the Phase 3 benchmarks using the same raw splits. Zone shares, interval counts, and preembedding scales use training only. Benchmark fitting uses training, model selection uses validation, and final scoring uses test.

## Phase 3 benchmark

- **Pickup wait.** Time from request to pickup. Calendar, provider, and recorded pickup zone are available to the benchmark. The recorded zone serves as a proxy for the requested zone. A matched comparison measures the effect of using the zone.
- **Next-hour earnings rate.** A 1% trim at each tail of `60 × driver_pay / (trip_time_minutes + 5)` for eligible trips in each pickup zone-hour. Inputs are the zone and calendar. Reported accuracy covers sampled zone-hours with eligible trips.

The benchmark compares a historical rule, Ridge regression, and histogram gradient boosting per task. It selects by validation MAE before preparing the held-out test datasets. Results include MAE, RMSE, R², subgroup errors, and day- and week-block bootstrap intervals. See the [Phase 3 report](../reports/phase3/report.pdf).

## Run the project

From `src`, use Python 3.12.

```powershell
python -m pip install -r .\code\requirements\requirements.txt
python .\code\main.py
```

The project entry point takes no arguments. It runs preparation, evaluation, and report generation in order. Benchmark datasets, models, predictions, and scores go to `code/temp_file/phase3`. The editable HTML, PDF, and bundled evidence go to `reports/phase3` in the repository. The report follows the Phase 2 layout.

To move the pipeline, copy `code` with its `requirements` and `raw_data` or `raw_datas` subfolders. A standalone copy writes its report to `code/output/phase3`. `code/_pipeline_paths.py` lists the required CSV filenames and defaults. To process another split, wire its input and output paths explicitly in `main.py` using the fitted training parameters. See [the agent guide](AGENT_GUIDE.txt) for the call sequence and evaluation constraints.
