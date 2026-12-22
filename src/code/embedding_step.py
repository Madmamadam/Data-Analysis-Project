"""Prepare numerical inputs and train an autoencoder for trip embeddings."""

import argparse
from contextlib import ExitStack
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
from merge_part import MERGED_ALL_INPUT_METADATA, SPLIT_METADATA, TEST_START_METADATA, VALIDATION_START_METADATA

PASS_THROUGH = -1
EXCLUDE = -2
STANDARD_SCALE = 1
MASKED_SCALE = 2
PREEMBEDDING_VERSION = b"2"
SCALERS_METADATA = b"tlc_preembedding_scalers"


@dataclass(frozen=True)
class _Rule:
    code: int
    mask: str | None


@dataclass(frozen=True)
class _Scaler:
    mean: float
    scale: float
    count: int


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


def _select_rules(rules: dict[str, _Rule], sources: dict[str, pq.ParquetFile]) -> dict[str, _Rule]:
    available = {name for source in sources.values() for name in source.schema_arrow.names}
    selected = {name: rule for name, rule in rules.items() if name in available}
    if not selected:
        raise ValueError("No Parquet columns match the included preembedding rules.")
    columns = _input_columns(selected)
    for role, source in sources.items():
        schema = source.schema_arrow
        for name in columns:
            index = schema.get_field_index(name)
            if index < 0:
                raise ValueError(f"Expected one preembedding input named {name!r} in the {role} Parquet.")
            data_type = schema.field(index).type
            if not (pa.types.is_integer(data_type) or pa.types.is_floating(data_type) or pa.types.is_boolean(data_type)):
                raise ValueError(f"Preembedding input {name!r} in the {role} Parquet must be numeric or boolean.")
    return selected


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


def _cache_matches(path: Path, expected: dict[bytes, bytes]) -> bool:
    metadata = io_part.cached_parquet_metadata(path) or {}
    return SCALERS_METADATA in metadata and all(metadata.get(key) == value for key, value in expected.items())


def prepare_preembedding(
    input_paths: dict[str, Path],
    output_paths: dict[str, Path],
    *,
    rules_path: Path,
    reuse_existing: bool = config.REUSE_PREEMBEDDING,
) -> dict[str, Path]:
    """Fit on train and transform each dataset with the same fitted scales."""
    paths = (*input_paths.values(), *output_paths.values(), rules_path)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Choose distinct paths for the preembedding inputs and outputs.")

    rules_data = rules_path.read_bytes()
    signatures = {split: io_part.file_signature(input_paths[split]) for split in config.SPLITS}
    cache_metadata = {
        b"tlc_preembedding": PREEMBEDDING_VERSION,
        b"tlc_preembedding_rules_sha256": sha256(rules_data).hexdigest().encode("ascii"),
        b"tlc_preembedding_working_input": signatures["all"],
        b"tlc_preembedding_training_input": signatures["train"],
        b"tlc_preembedding_validation_input": signatures["validation"],
        b"tlc_preembedding_test_input": signatures["test"],
    }
    metadata = {split: {**cache_metadata, SPLIT_METADATA: split.encode("ascii")} for split in config.SPLITS}
    if reuse_existing and all(_cache_matches(output_paths[split], values) for split, values in metadata.items()):
        print_status(f"Reusing preembedding datasets in {output_paths['all'].parent}")
        return output_paths

    with ExitStack() as stack:
        sources = {split: stack.enter_context(pq.ParquetFile(input_paths[split])) for split in config.SPLITS}
        rules = _select_rules(_load_rules(rules_data), sources)
        all_metadata = sources["all"].metadata.metadata or {}
        keys = (
            VALIDATION_START_METADATA, TEST_START_METADATA, MERGED_ALL_INPUT_METADATA,
            b"tlc_feature_training_input", b"tlc_feature_zone_lookup",
        )
        shared = {key: all_metadata.get(key) for key in keys}
        if None in shared.values():
            raise ValueError("The feature files must record their split dates and input versions.")
        for split, source in sources.items():
            footer = source.metadata.metadata or {}
            expected = {**shared, SPLIT_METADATA: split.encode("ascii")}
            if any(footer.get(key) != value for key, value in expected.items()):
                raise ValueError(f"The {split} feature file must match the full feature file and split dates.")

        training = sources["train"]
        print_status(f"Fitting preembedding scales on {training.metadata.num_rows:,} training rows", flush=True)
        scalers = _fit_scalers(training, rules)
        parameters = {name: asdict(scaler) for name, scaler in scalers.items()}
        fitted_metadata = {
            SCALERS_METADATA: json.dumps(parameters, allow_nan=False).encode("utf-8"),
            **shared,
        }
        schema = pa.schema([pa.field(name, pa.float32(), nullable=False) for name in rules])
        with ExitStack() as outputs:
            for split, source in sources.items():
                split_schema = schema.with_metadata({**metadata[split], **fitted_metadata})
                writer = outputs.enter_context(io_part.write_parquet(output_paths[split], split_schema))
                _write_transformed(source, writer, split_schema, rules, scalers)
            if any(io_part.file_signature(input_paths[split]) != signature for split, signature in signatures.items()):
                raise RuntimeError("A preembedding input changed during processing. Run the pipeline again.")
            if rules_path.read_bytes() != rules_data:
                raise RuntimeError("The preembedding rules changed during processing. Run the pipeline again.")

        for split, source in sources.items():
            print_status(f"Saved {source.metadata.num_rows:,} {split} rows to {output_paths[split]}")
    return output_paths


def main(
    *,
    preembedding_only: bool = False,
    settings: config.EmbeddingSettings = config.EMBEDDING,
) -> dict[str, Path] | tuple[Path, Path]:
    """Prepare all four Parquets and optionally train the standalone encoder."""
    prepared = prepare_preembedding(
        config.WORKING_PARQUETS, config.PREEMBEDDING_PARQUETS,
        rules_path=config.PREEMBEDDING_RULES,
    )
    if preembedding_only:
        return prepared

    from autoencoder_part import train_and_embed

    return train_and_embed(
        prepared["all"], prepared["train"], config.MERGED_PARQUETS["all"],
        validation_path=prepared["validation"], settings=settings,
    )



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preembedding-only", action="store_true", help="Write scaled features only")
    parser.add_argument("--device", default=config.EMBEDDING.device, help="PyTorch device for training")
    parser.add_argument("--time-limit", type=float, default=config.EMBEDDING.time_limit_seconds, help="Training limit in seconds")
    args = parser.parse_args()
    main(
        preembedding_only=args.preembedding_only,
        settings=replace(config.EMBEDDING, device=args.device, time_limit_seconds=args.time_limit),
    )
