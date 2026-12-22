"""Default main.py paths relative to the portable code directory."""

from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
RAW_DIR = CODE_DIR / "raw_datas"
if not RAW_DIR.is_dir():
    RAW_DIR = CODE_DIR / "raw_data"

CSV_2024 = RAW_DIR / "hvfhv_2024_oct-dec_2p5pct.csv"
CSV_2025 = RAW_DIR / "hvfhv_2025_2p5pct.csv"
CSV_2026 = RAW_DIR / "hvfhv_2026_jan-sep_2p5pct.csv"

TEMP_DIR = CODE_DIR / "temp_file"
LEGACY_MERGED = TEMP_DIR / "merged.parquet"
MERGED_ALL = TEMP_DIR / "merged_all.parquet"
MERGED_TRAIN = TEMP_DIR / "merged_train.parquet"
MERGED_VALIDATION = TEMP_DIR / "merged_validation.parquet"
MERGED_TEST = TEMP_DIR / "merged_test.parquet"
STANDARDIZED_TRAIN = TEMP_DIR / "standardized_train.parquet"
WORKING_TRAIN = TEMP_DIR / "working_train.parquet"
PREEMBEDDING_TRAIN = TEMP_DIR / "preembedding_train.parquet"
TRIP_COUNTS = TEMP_DIR / "trip_counts_15min.parquet"
ZONE_SHARES = TEMP_DIR / "zone_trip_shares.csv"
PHASE3_DIR = TEMP_DIR / "phase3"
REPORT_DIR = (
    CODE_DIR.parent.parent / "reports" / "phase3"
    if CODE_DIR.parent.name == "src"
    else CODE_DIR / "output" / "phase3"
)

REQUIREMENTS_DIR = CODE_DIR / "requirements"
TAXI_ZONE_LOOKUP = REQUIREMENTS_DIR / "taxi_zone_lookup.csv"
PREEMBEDDING_RULES = REQUIREMENTS_DIR / "preembedding_rules.json"
REPORT_ASSETS = REQUIREMENTS_DIR / "phase3_report"
