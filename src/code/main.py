from pathlib import Path

import config
import embedding_step
import feature_engineering_step
import merge_part
import standardize_part


def main() -> Path:
    """Prepare all four datasets and return the test input for the next stage."""
    merge_part.merge_csvs(
        config.RAW_DIR, config.MERGED_PARQUETS["all"], config.REUSE_MERGED_PARQUET,
        legacy_path=config.LEGACY_MERGED_PARQUET,
    )
    merge_part.split_merged(
        config.MERGED_PARQUETS, config.VALIDATION_START, config.TEST_START,
        reuse_existing=config.REUSE_MERGED_PARQUET,
    )
    for split in config.SPLITS:
        standardize_part.standardize_parquet(
            config.MERGED_PARQUETS[split], config.STANDARDIZED_PARQUETS[split],
            reuse_existing=config.REUSE_STANDARDIZED_PARQUET,
        )
    features = feature_engineering_step.add_features(
        config.STANDARDIZED_PARQUETS, config.MERGED_PARQUETS, config.WORKING_PARQUETS,
        interval_path=config.TRIP_COUNTS_PARQUET,
        zone_lookup_path=config.TAXI_ZONE_LOOKUP,
        zone_shares_path=config.ZONE_SHARES_CSV,
        reuse_existing=config.REUSE_FEATURE_ENGINEERING,
    )
    preembedding = embedding_step.prepare_preembedding(
        features, config.PREEMBEDDING_PARQUETS,
        rules_path=config.PREEMBEDDING_RULES,
        reuse_existing=config.REUSE_PREEMBEDDING,
    )
    return preembedding["test"]


if __name__ == "__main__":
    main()
