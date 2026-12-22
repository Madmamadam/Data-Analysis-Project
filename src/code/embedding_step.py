"""Prepare numerical inputs and train an autoencoder for trip embeddings."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import sqrt
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import config
import io_part
from console import print_status
from feature_engineering_step import ZONE_LOOKUP_METADATA, ZONE_SHARES_METADATA
from merge_part import MERGED_ALL_INPUT_METADATA, SPLIT_METADATA, TEST_START_METADATA, VALIDATION_START_METADATA

PASS_THROUGH = -1
EXCLUDE = -2
STANDARD_SCALE = 1
MASKED_SCALE = 2
PREEMBEDDING_VERSION = b"3"
SCALERS_METADATA = b"tlc_preembedding_scalers"
FEATURE_PROVENANCE = (
    VALIDATION_START_METADATA, TEST_START_METADATA, MERGED_ALL_INPUT_METADATA,
    ZONE_LOOKUP_METADATA, ZONE_SHARES_METADATA,
)


@dataclass(frozen=True)
class _Rule:
    code: int
    mask: str | None


@dataclass(frozen=True)
class _Scaler:
    mean: float
    scale: float
    count: int


@dataclass(frozen=True)
class PreembeddingFit:
    rules: dict[str, _Rule]
    scalers: dict[str, _Scaler]
    metadata: dict[bytes, bytes]


@dataclass
class _RunningStats:
    count: int = 0
    mean: float = 0.0
    squared_deviations: float = 0.0

    def update(self, values: np.ndarray) -> None:
        batch_count = len(values)
        if not batch_count:
            return

        # Pool each batch's mean and variance without retaining its rows.
        origin = float(values[0])
        offsets = values - origin
        batch_mean = origin + float(offsets.mean())
        total = self.count + batch_count
        difference = batch_mean - self.mean
        batch_weight = batch_count / total
        between_batches = self.count * batch_weight * difference
        self.squared_deviations += float(offsets.var()) * batch_count + difference * between_batches
        self.mean += difference * batch_weight
        self.count = total

    def scaler(self) -> _Scaler:
        scale = sqrt(self.squared_deviations / self.count) if self.count else 0.0
        return _Scaler(self.mean, scale or 1.0, self.count)


def _load_rules(data: bytes) -> dict[str, _Rule]:
    definitions = json.loads(data)
    if not isinstance(definitions, dict):
        raise ValueError("Preembedding rules must be a JSON object keyed by feature name.")

    rules = {}
    for name, definition in definitions.items():
        code = definition.get("code") if isinstance(definition, dict) else None
        if type(code) is not int or code not in (PASS_THROUGH, EXCLUDE, STANDARD_SCALE, MASKED_SCALE):
            raise ValueError(f"Preembedding rule for {name!r} must have code -2, -1, 1, or 2.")
        mask = definition.get("mask")
        if code == MASKED_SCALE:
            if not isinstance(mask, str) or not mask.strip() or mask == name:
                raise ValueError(f"Preembedding rule for {name!r} must name another column as its mask.")
        elif "mask" in definition:
            raise ValueError(f"Preembedding rule for {name!r} can only set a mask with code 2.")
        if code != EXCLUDE:
            rules[name] = _Rule(code, mask)
    return rules


def _input_columns(rules: dict[str, _Rule]) -> list[str]:
    masks = (rule.mask for rule in rules.values() if rule.mask is not None)
    return list(dict.fromkeys([*rules, *masks]))


def _validate_columns(schema: pa.Schema, rules: dict[str, _Rule]) -> None:
    if not rules:
        raise ValueError("No Parquet columns match the included preembedding rules.")
    for name in _input_columns(rules):
        index = schema.get_field_index(name)
        if index < 0:
            raise ValueError(f"Expected one preembedding input named {name!r}.")
        data_type = schema.field(index).type
        if not (pa.types.is_integer(data_type) or pa.types.is_floating(data_type) or pa.types.is_boolean(data_type)):
            raise ValueError(f"Preembedding input {name!r} must be numeric or boolean.")


def _usable_values(batch: pa.RecordBatch, name: str, mask: str | None) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(batch.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)
    valid = np.isfinite(values)
    if mask is not None:
        valid &= batch.column(mask).to_numpy(zero_copy_only=False) == 1
    return values, valid


def _fit_scalers(training: pq.ParquetFile, rules: dict[str, _Rule]) -> dict[str, _Scaler]:
    scaled = {name: rule for name, rule in rules.items() if rule.code != PASS_THROUGH}
    stats = {name: _RunningStats() for name in scaled}
    if scaled:
        for batch in training.iter_batches(batch_size=config.CHUNK_ROWS, columns=_input_columns(scaled)):
            for name, rule in scaled.items():
                values, valid = _usable_values(batch, name, rule.mask)
                stats[name].update(values[valid])
    return {name: summary.scaler() for name, summary in stats.items()}


def _write_transformed(
    source: pq.ParquetFile, writer: pq.ParquetWriter, schema: pa.Schema,
    rules: dict[str, _Rule], scalers: dict[str, _Scaler],
) -> None:
    for batch in source.iter_batches(batch_size=config.CHUNK_ROWS, columns=_input_columns(rules)):
        columns = []
        for name, rule in rules.items():
            values, valid = _usable_values(batch, name, rule.mask)
            values = values[valid]
            scaler = scalers.get(name)
            result = np.zeros(batch.num_rows, dtype=np.float32)
            with np.errstate(over="ignore", invalid="ignore"):
                if scaler is not None:
                    values = (values - scaler.mean) / scaler.scale
                result[valid] = values
            if not np.isfinite(result).all():
                raise ValueError(f"Preembedding output for {name!r} exceeds the finite float32 range.")
            columns.append(pa.array(result))
        writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))


def fit_preembedding(training_path: Path, rules_path: Path) -> PreembeddingFit:
    """Fit the rules and scaler parameters on a training dataset."""
    signature = io_part.file_signature(training_path)
    rules_data = rules_path.read_bytes()
    with pq.ParquetFile(training_path) as training:
        footer = training.metadata.metadata or {}
        if footer.get(SPLIT_METADATA, b"train") != b"train":
            raise ValueError("Fit preembedding scales on the training dataset.")
        selected = {name: rule for name, rule in _load_rules(rules_data).items() if name in training.schema_arrow.names}
        _validate_columns(training.schema_arrow, selected)
        print_status(f"Fitting preembedding scales on {training.metadata.num_rows:,} training rows", flush=True)
        scalers = _fit_scalers(training, selected)
        if io_part.file_signature(training_path) != signature or rules_path.read_bytes() != rules_data:
            raise RuntimeError("The training dataset or rules changed during fitting. Run the pipeline again.")

    parameters = {name: asdict(scaler) for name, scaler in scalers.items()}
    metadata = {
        **{key: footer[key] for key in FEATURE_PROVENANCE if key in footer},
        b"tlc_preembedding": PREEMBEDDING_VERSION,
        b"tlc_preembedding_rules_sha256": sha256(rules_data).hexdigest().encode("ascii"),
        b"tlc_preembedding_training_input": signature,
        SCALERS_METADATA: json.dumps(parameters, allow_nan=False).encode("utf-8"),
    }
    return PreembeddingFit(selected, scalers, metadata)


def prepare_preembedding(input_path: Path, output_path: Path, fitted: PreembeddingFit) -> Path:
    """Write one dataset using already fitted feature rules and scalers."""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Choose distinct preembedding input and output paths.")
    signature = io_part.file_signature(input_path)
    with pq.ParquetFile(input_path) as source:
        footer = source.metadata.metadata or {}
        role = footer.get(SPLIT_METADATA, b"all")
        if role == b"train" and signature != fitted.metadata[b"tlc_preembedding_training_input"]:
            raise ValueError("The training Parquet changed after fitting its preembedding scales.")
        for key in FEATURE_PROVENANCE:
            if key in footer and fitted.metadata.get(key) != footer[key]:
                raise ValueError("Use the training scales for this feature dataset and its split dates.")
        metadata = {**fitted.metadata, SPLIT_METADATA: role, b"tlc_preembedding_input": signature}
        if config.REUSE_PREEMBEDDING:
            cached = io_part.cached_parquet_metadata(output_path) or {}
            if all(cached.get(key) == value for key, value in metadata.items()):
                print_status(f"Reusing preembedding data: {output_path}")
                return output_path

        _validate_columns(source.schema_arrow, fitted.rules)
        schema = pa.schema([pa.field(name, pa.float32(), nullable=False) for name in fitted.rules], metadata=metadata)
        with io_part.write_parquet(output_path, schema) as writer:
            _write_transformed(source, writer, schema, fitted.rules, fitted.scalers)
            if io_part.file_signature(input_path) != signature:
                raise RuntimeError("The preembedding input changed during processing. Run the pipeline again.")
        print_status(f"Saved {source.metadata.num_rows:,} preembedding rows to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preembedding-only", action="store_true", help="Write scaled features only")
    parser.add_argument("--input", type=Path, help="Feature dataset to transform")
    parser.add_argument("--fit-from", type=Path, help="Training feature dataset (defaults to --input)")
    parser.add_argument("--rules", type=Path, help="Preembedding rules JSON")
    parser.add_argument("--output", type=Path, help="Scaled feature Parquet to write")
    parser.add_argument("--full", type=Path, help="Full preembedding Parquet for encoder output")
    parser.add_argument("--training", type=Path, help="Training preembedding Parquet for fitting")
    parser.add_argument("--validation", type=Path, help="Validation preembedding Parquet for early stopping")
    parser.add_argument("--merged", type=Path, help="Matching full raw merge")
    parser.add_argument("--output-dir", type=Path, help="Encoder and embeddings destination")
    parser.add_argument("--device", default=config.EMBEDDING.device, help="PyTorch device for training")
    parser.add_argument("--time-limit", type=float, default=config.EMBEDDING.time_limit_seconds, help="Training limit in seconds")
    args = parser.parse_args()
    if args.preembedding_only:
        if not (args.input and args.rules and args.output):
            parser.error("--preembedding-only requires --input, --rules, and --output.")
        training_path = args.fit_from or args.input
        if args.output.resolve() in {args.rules.resolve(), training_path.resolve()}:
            parser.error("Choose an output path distinct from the feature input and rules.")
        fitted = fit_preembedding(training_path, args.rules)
        prepare_preembedding(args.input, args.output, fitted)
        return

    if not (args.full and args.training and args.merged and args.output_dir):
        parser.error("Encoder training requires --full, --training, --merged, and --output-dir.")
    from autoencoder_part import train_and_embed

    train_and_embed(
        args.full, args.training, args.merged, validation_path=args.validation, output_dir=args.output_dir,
        settings=replace(config.EMBEDDING, device=args.device, time_limit_seconds=args.time_limit),
    )


if __name__ == "__main__":
    main()
