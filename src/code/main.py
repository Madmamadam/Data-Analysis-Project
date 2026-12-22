from pathlib import Path

import _pipeline_paths as paths
import embedding_step
import feature_engineering_step
import merge_part
import standardize_part


def main() -> Path:
    """Split the raw trips and return the prepared training dataset."""
    merged = merge_part.merge_csvs(
        paths.CSV_2024, paths.CSV_2025, paths.CSV_2026, paths.MERGED_ALL, legacy_path=paths.LEGACY_MERGED,
    )
    splits = merge_part.split_merged(
        merged, train_path=paths.MERGED_TRAIN, validation_path=paths.MERGED_VALIDATION, test_path=paths.MERGED_TEST,
    )
    train = splits["train"]
    standardized = standardize_part.standardize_parquet(train, paths.STANDARDIZED_TRAIN)
    features = feature_engineering_step.add_features(
        standardized, train, paths.WORKING_TRAIN,
        interval_path=paths.TRIP_COUNTS,
        zone_lookup_path=paths.TAXI_ZONE_LOOKUP,
        zone_shares_path=paths.ZONE_SHARES,
    )
    fitted = embedding_step.fit_preembedding(features, paths.PREEMBEDDING_RULES)
    return embedding_step.prepare_preembedding(features, paths.PREEMBEDDING_TRAIN, fitted)


if __name__ == "__main__":
    main()
