from dataclasses import dataclass
from datetime import date

# Reuse valid outputs. Rebuilding an upstream step invalidates downstream reuse.
support_reuse = True  # Set to False to rebuild all steps from the raw CSV files.
REUSE_MERGED_PARQUET = True and support_reuse  # Set to False to rebuild the merge from the CSV files.
REUSE_STANDARDIZED_PARQUET = False and support_reuse  # Set to False to standardize the merge again.
REUSE_FEATURE_ENGINEERING = False and support_reuse  # Set to False to rebuild features and the interval table.
REUSE_PREEMBEDDING = True and support_reuse  # Reuse scaled files when the inputs and rules match.
REUSE_EMBEDDING = True and support_reuse  # Reuse the encoder and embeddings for matching inputs and settings.
CHUNK_ROWS = 100_000
ROWS_2024_METADATA = b"tlc_rows_from_2024"
EMBEDDING_ENCODER_HASH = b"tlc_embedding_encoder_sha256"

VALIDATION_START = date(2026, 6, 1)
TEST_START = date(2026, 8, 1)


@dataclass(frozen=True)
class EmbeddingSettings:
    hidden_dims: tuple[int, ...] = (32, 16)
    embedding_dim: int = 6
    negative_slope: float = 0.01
    batch_size: int = 16_384
    learning_rate: float = 1e-3
    max_epochs: int = 8
    patience: int = 2
    min_delta: float = 1e-4
    time_limit_seconds: float = 240.0
    validation_rows: int = 32_768
    seed: int = 42
    device: str = "cpu"
    mixed_precision: bool = True
    cpu_threads: int = 4


EMBEDDING = EmbeddingSettings()


@dataclass(frozen=True)
class ClusteringSettings:
    k_candidates: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10, 15, 20)
    seeds: tuple[int, ...] = (42, 43, 44)
    training_rows: int = 500_000
    evaluation_rows: int = 10_000
    sample_seed: int = 45
    final_seed: int = 46
    batch_size: int = 8_192
    init: str = "k-means++"
    init_size: int | None = None
    n_init: int = 3
    max_iter: int = 100
    max_no_improvement: int | None = 10
    tol: float = 0.0
    reassignment_ratio: float = 0.01
    final_passes: int = 1
    silhouette_metric: str = "euclidean"
    silhouette_memory_mib: int = 64
    threads: int = 4
    encoder_device: str = "cpu"


CLUSTERING = ClusteringSettings()


@dataclass(frozen=True)
class Phase3Settings:
    observation_end: date = date(2026, 10, 1)
    timezone: str = "America/New_York"
    seed: int = 42
    fit_rows: int = 350_000
    threads: int = 4
    bootstrap_draws: int = 800
    ridge_alphas: tuple[float, ...] = (1.0, 20.0)
    boosting_candidates: tuple[tuple[int, int], ...] = ((80, 15), (140, 31))
    minimum_history: int = 10
    earnings_overhead_minutes: int = 5
    earnings_max_trip_hours: int = 6
    trim_each_tail: float = 0.01


PHASE3 = Phase3Settings()
