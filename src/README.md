# Phase 3 trip prediction

Phase 3 uses sampled New York City for-hire trips to predict pickup wait in minutes and the driver pay rate for trips starting in each pickup zone in the next hour.

## Current pipeline

The pipeline prepares trip records for training and evaluation. It puts completed trips into chronological splits using local drop-off time. Training ends before June 1, 2026, validation runs through July 31, and test starts August 1. Both cutoffs are in `code/config.py`. Trips without a valid drop-off time stay in the full dataset.

The merge and split write `merged_all.parquet` and the three raw splits. `main.py` then sends `merged_train.parquet` through standardization, feature engineering, and preembedding. It returns `preembedding_train.parquet`. Validation and test finish at the raw split stage. Zone shares, interval counts, and preembedding scales use the training split.

## Phase 3 benchmark

- **Pickup wait.** Time from request to pickup. Calendar, provider, and recorded pickup zone are available to the benchmark. The recorded zone serves as a proxy for the requested zone. A matched comparison measures the effect of using the zone.
- **Next-hour earnings rate.** A 1% trim at each tail of `60 × driver_pay / (trip_time_minutes + 5)` for eligible trips in each pickup zone-hour. Inputs are the zone and calendar. Reported accuracy covers sampled zone-hours with eligible trips.

The benchmark compares a historical rule, Ridge regression, and histogram gradient boosting per task. It selects by validation MAE before preparing the held-out test datasets. Results include MAE, RMSE, R², subgroup errors, and day- and week-block bootstrap intervals. See the [Phase 3 report](../reports/phase3/report.pdf).

## Run preprocessing

From `src`, use Python 3.12.

```powershell
python -m pip install -r .\code\requirements\requirements.txt
python .\code\main.py
python .\code\main.py --phase3
```

The benchmark writes datasets, models, predictions, and scores to `code/temp_file/phase3`. The report folder includes its editable HTML, bundled benchmark results and figures, and rendering instructions. Standalone encoder and clustering commands accept paths on the command line.

To move the pipeline, copy `code` with its `requirements` and `raw_data` or `raw_datas` subfolders. `code/_pipeline_paths.py` lists the required CSV filenames and defaults. Outputs go to `code/temp_file`. To process another split, wire its input and output paths explicitly in `main.py` using the fitted training parameters. See [the agent guide](AGENT_GUIDE.txt) for the call sequence and evaluation constraints.
