# Phase 3 trip prediction

Phase 3 uses sampled New York City for-hire trip records to study two predictions. One estimates how long a rider will wait for pickup. The other estimates how much revenue a taxi zone will generate in the next hour.

## Current pipeline

The pipeline prepares trip records for training and evaluation. It puts completed trips into chronological splits using local drop-off time. Training ends before June 1, 2026, validation runs through July 31, and test starts August 1. Both cutoffs are in `code/config.py`. Trips without a valid drop-off time stay in the full dataset.

Merge, standardization, feature engineering, and preembedding each write `_all`, `_train`, `_validation`, and `_test` Parquets. Zone shares and preembedding scales are fitted on training data. The main entry point returns `preembedding_test.parquet` for downstream use. The standalone encoder and clustering scripts are available, and both prediction models still need to be implemented.

## Prediction inputs

- **Pickup wait.** The training target is `request_to_pickup_minutes` from `working_train.parquet`. Candidate inputs at request time include calendar features, request flags, the requested pickup zone, and previous completed interval counts if a live feed supplies them. Check that the recorded zone agrees with the zone known at booking before using it. Score predictions with mean absolute error in minutes.
- **Next-hour revenue.** The intended output is one revenue forecast per zone for the coming hour. Train on past zone-hour observations and use calendar features and revenue and trip counts available by the forecast time. The raw merge contains the zone, timestamps, fare components, driver pay, and sampling weights needed to construct a target. Define whose revenue to count, when to attribute it, and whether to estimate full-market totals before training. Score predictions with mean absolute error in currency per zone-hour once that target is fixed.

## Run preprocessing

From `src`, use Python 3.12.

```powershell
python -m pip install -r .\code\requirements\requirements.txt
python .\code\main.py
```

Run `code/embedding_step.py` to train the encoder and `code/clustring_step.py` to cluster trips.

To move the pipeline, copy `code` with its `requirements` and `raw_data` or `raw_datas` subfolders. `code/config.py` lists the three required CSV filenames. Outputs go to `code/temp_file`. See [the agent guide](AGENT_GUIDE.txt) for data and evaluation constraints.
