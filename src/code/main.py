from dataclasses import asdict
from pathlib import Path

import _pipeline_paths as paths
import config
from console import print_status
import embedding_step
import feature_engineering_step
import io_part
import merge_part
import phase3_data
import phase3_models
import phase3_pdf
import phase3_report
import phase3_results
import standardize_part


def _raw_splits() -> dict[str, Path]:
    merged = merge_part.merge_csvs(
        paths.CSV_2024, paths.CSV_2025, paths.CSV_2026, paths.MERGED_ALL, legacy_path=paths.LEGACY_MERGED,
    )
    return merge_part.split_merged(
        merged, train_path=paths.MERGED_TRAIN, validation_path=paths.MERGED_VALIDATION, test_path=paths.MERGED_TEST,
    )


def main() -> Path:
    """Prepare training data, run both benchmarks, and generate the report."""
    splits = _raw_splits()
    train = splits["train"]
    standardized_train = standardize_part.standardize_parquet(train, paths.STANDARDIZED_TRAIN)
    features_train = feature_engineering_step.add_features(
        standardized_train, train, paths.WORKING_TRAIN,
        interval_path=paths.TRIP_COUNTS,
        zone_lookup_path=paths.TAXI_ZONE_LOOKUP,
        zone_shares_path=paths.ZONE_SHARES,
    )
    fitted_train = embedding_step.fit_preembedding(features_train, paths.PREEMBEDDING_RULES)
    prepared_train = embedding_step.prepare_preembedding(features_train, paths.PREEMBEDDING_TRAIN, fitted_train)
    benchmark = _run_benchmarks(splits, paths.PHASE3_DIR, paths.TAXI_ZONE_LOOKUP)
    report = phase3_report.build_report(benchmark, paths.REPORT_DIR, paths.REPORT_ASSETS)
    pdf = phase3_pdf.render(report)
    print_status(f"Saved editable report to {report}")
    print_status(f"Saved PDF report to {pdf}")
    return prepared_train


def _run_benchmarks(splits: dict[str, Path], output_dir: Path, zone_lookup_path: Path) -> Path:
    """Run both task benchmarks with the test stage after validation selection."""
    fitted, validation_results = {}, {}
    settings = asdict(config.PHASE3)
    settings["observation_end"] = config.PHASE3.observation_end.isoformat()
    settings["validation_start"] = config.VALIDATION_START.isoformat()
    settings["test_start"] = config.TEST_START.isoformat()
    phase3_results.write_json(output_dir / "settings.json", settings)
    for task in ("pickup_wait", "earnings"):
        output = output_dir / task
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
            phase3_results.plot_earnings_exploration(training, zone_lookup_path, output)

    test_results = {}
    for task, (models, selection) in fitted.items():
        output = output_dir / task
        test = phase3_data.prepare_dataset(splits["test"], output / "test.parquet", task)
        test_results[task] = phase3_results.evaluate(models, selection, test, output, "test")

    return phase3_results.write_json(output_dir / "benchmark.json", {
        "settings": settings,
        "selection": {task: selection for task, (_, selection) in fitted.items()},
        "validation": validation_results,
        "test": test_results,
    })


if __name__ == "__main__":
    main()
