import argparse
from dataclasses import asdict
from pathlib import Path

import _pipeline_paths as paths
import config
import embedding_step
import feature_engineering_step
import merge_part
import standardize_part


def _raw_splits() -> dict[str, Path]:
    merged = merge_part.merge_csvs(
        paths.CSV_2024, paths.CSV_2025, paths.CSV_2026, paths.MERGED_ALL, legacy_path=paths.LEGACY_MERGED,
    )
    return merge_part.split_merged(
        merged, train_path=paths.MERGED_TRAIN, validation_path=paths.MERGED_VALIDATION, test_path=paths.MERGED_TEST,
    )


def main() -> Path:
    """Split the raw trips and return the prepared training dataset."""
    train = _raw_splits()["train"]
    standardized_train = standardize_part.standardize_parquet(train, paths.STANDARDIZED_TRAIN)
    features_train = feature_engineering_step.add_features(
        standardized_train, train, paths.WORKING_TRAIN,
        interval_path=paths.TRIP_COUNTS,
        zone_lookup_path=paths.TAXI_ZONE_LOOKUP,
        zone_shares_path=paths.ZONE_SHARES,
    )
    fitted_train = embedding_step.fit_preembedding(features_train, paths.PREEMBEDDING_RULES)
    return embedding_step.prepare_preembedding(features_train, paths.PREEMBEDDING_TRAIN, fitted_train)


def run_phase3() -> Path:
    """Run both task benchmarks with the test stage after validation selection."""
    import io_part
    import phase3_data
    import phase3_models
    import phase3_results

    splits = _raw_splits()
    root = paths.PHASE3_DIR
    fitted, validation_results = {}, {}
    settings = asdict(config.PHASE3)
    settings["observation_end"] = config.PHASE3.observation_end.isoformat()
    settings["validation_start"] = config.VALIDATION_START.isoformat()
    settings["test_start"] = config.TEST_START.isoformat()
    phase3_results.write_json(root / "settings.json", settings)
    for task in ("pickup_wait", "earnings"):
        output = root / task
        training = phase3_data.prepare_dataset(splits["train"], output / "train.parquet", task)
        validation = phase3_data.prepare_dataset(splits["validation"], output / "validation.parquet", task)
        models, selection = phase3_models.fit_comparison(training, validation, task)
        selection["training_eligibility"] = phase3_results.eligibility(training)
        selection["input_signatures"] = {
            "train": io_part.file_signature(training).decode("ascii"),
            "validation": io_part.file_signature(validation).decode("ascii"),
        }
        phase3_results.save_frozen_models(output, models, selection)
        validation_results[task] = phase3_results.evaluate(models, selection, validation, output, "validation")
        fitted[task] = models, selection
        if task == "earnings":
            phase3_results.plot_earnings_exploration(training, paths.TAXI_ZONE_LOOKUP, output)

    test_results = {}
    for task, (models, selection) in fitted.items():
        output = root / task
        test = phase3_data.prepare_dataset(splits["test"], output / "test.parquet", task)
        test_results[task] = phase3_results.evaluate(models, selection, test, output, "test")

    return phase3_results.write_json(root / "benchmark.json", {
        "settings": settings,
        "selection": {task: selection for task, (_, selection) in fitted.items()},
        "validation": validation_results,
        "test": test_results,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", action="store_true", help="Run the Phase 3 predictive benchmarks")
    if parser.parse_args().phase3:
        run_phase3()
    else:
        main()
