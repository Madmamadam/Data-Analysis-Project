"""Add taxi-zone and previous-interval features to the four trip datasets."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

import config
import io_part
from console import print_status
from merge_part import MERGED_ALL_INPUT_METADATA, SPLIT_METADATA, TEST_START_METADATA, VALIDATION_START_METADATA
from standardize_part import (
    DROPOFF_TIMESTAMP,
    MERGED_INPUT_METADATA,
    PICKUP_TIMESTAMP,
    REQUEST_TIMESTAMP,
    STANDARDIZATION_VERSION,
    STANDARDIZED_METADATA,
    raw_timestamps,
)

INTERVAL_SECONDS = 900
INTERVAL_START = "interval_start_datetime"
EVENT_COUNTS = {PICKUP_TIMESTAMP: "pickup_count", DROPOFF_TIMESTAMP: "dropoff_count"}
FEATURES_METADATA = b"tlc_feature_engineering"
FEATURES_VERSION = b"7"
ZONE_LOOKUP_METADATA = b"tlc_feature_zone_lookup"
LEGACY_VALIDATION_START_METADATA = b"tlc_validation_start_month"
LOCATION_IDS = {"PULocationID": "pickup", "DOLocationID": "dropoff"}
ZONE_ATTRIBUTES = {"latitude": pa.float64(), "longitude": pa.float64(), "is_airport": pa.uint8()}
ZONE_SHARE = "trip_endpoint_share"
LOCATION_ATTRIBUTES = {**ZONE_ATTRIBUTES, "location_valid": pa.uint8(), ZONE_SHARE: pa.float64()}
LOCATION_FIELDS = [
    pa.field(f"{endpoint}_{name}", data_type, nullable=False)
    for endpoint in LOCATION_IDS.values()
    for name, data_type in LOCATION_ATTRIBUTES.items()
]
FEATURE_FIELDS = [pa.field(f"{count}_prev_15min", pa.int64()) for count in EVENT_COUNTS.values()]
REPLACED_COLUMNS = {*LOCATION_IDS, *(field.name for field in LOCATION_FIELDS + FEATURE_FIELDS)}


def _paired_batches(source: pq.ParquetFile, merged: pq.ParquetFile, columns, time_columns):
    """Read matching row slices even when the files yield different batch sizes."""
    batches = source.iter_batches(batch_size=config.CHUNK_ROWS, columns=columns)
    raw_batches = merged.iter_batches(batch_size=config.CHUNK_ROWS, columns=time_columns)
    batch, raw = next(batches, None), next(raw_batches, None)
    while batch is not None and raw is not None:
        rows = min(batch.num_rows, raw.num_rows)
        yield batch.slice(0, rows), raw.slice(0, rows)
        batch = next(batches, None) if rows == batch.num_rows else batch.slice(rows)
        raw = next(raw_batches, None) if rows == raw.num_rows else raw.slice(rows)
    if batch is not None or raw is not None:
        raise ValueError("The working Parquet and raw merge have different row counts.")


def _load_zone_lookup(data: bytes) -> pa.RecordBatch:
    types = {"LocationID": pa.int32(), **dict.fromkeys(ZONE_ATTRIBUTES, pa.string())}
    table = arrow_csv.read_csv(
        pa.py_buffer(data),
        convert_options=arrow_csv.ConvertOptions(include_columns=list(types), column_types=types),
    )
    ids = table["LocationID"].combine_chunks()
    if not table.num_rows or ids.null_count or pc.count_distinct(ids).as_py() != table.num_rows:
        raise ValueError("The taxi-zone lookup must contain unique, nonempty LocationIDs.")

    values = {name: pd.to_numeric(table[name].to_pandas(), errors="coerce") for name in ZONE_ATTRIBUTES}
    # Use the same NYC and Newark coordinate bounds as the lookup updater.
    valid = (
        values["latitude"].between(40.45, 40.95, inclusive="neither")
        & values["longitude"].between(-74.30, -73.65, inclusive="neither")
        & values["is_airport"].isin([0, 1])
        & ~ids.to_pandas().isin([264, 265])
    )
    columns = [pa.array(values[name].where(valid, 0), type=data_type) for name, data_type in ZONE_ATTRIBUTES.items()]
    columns.append(pa.array(valid.astype("uint8")))
    return pa.RecordBatch.from_arrays([ids, *columns], names=["LocationID", *ZONE_ATTRIBUTES, "location_valid"])


def _build_zone_shares(
    source: pq.ParquetFile, merged: pq.ParquetFile, zones: pa.RecordBatch, validation_start: pd.Timestamp,
) -> pa.Table:
    """Count mapped training endpoints available before validation."""
    zone_ids = zones.column("LocationID")
    mapped = zones.column("location_valid").to_numpy().astype(bool)
    counts = {f"{endpoint}_count": np.zeros(len(zone_ids), dtype=np.int64) for endpoint in LOCATION_IDS.values()}
    id_columns = {name: endpoint for name, endpoint in LOCATION_IDS.items() if name in source.schema_arrow.names}
    if id_columns:
        for batch, raw in _paired_batches(source, merged, list(id_columns), [PICKUP_TIMESTAMP]):
            pickup = pa.array(raw_timestamps(raw, PICKUP_TIMESTAMP).lt(validation_start))
            for id_column, endpoint in id_columns.items():
                ids = batch.column(id_column)
                if endpoint == "pickup":
                    ids = ids.filter(pickup)
                indexes = pc.index_in(ids, value_set=zone_ids, skip_nulls=True)
                counts[f"{endpoint}_count"] += np.bincount(pc.drop_null(indexes).to_numpy(), minlength=len(zone_ids))

    for values in counts.values():
        values[~mapped] = 0
    endpoints = counts["pickup_count"] + counts["dropoff_count"]
    shares = endpoints / max(1, endpoints.sum())
    return pa.table({"LocationID": zone_ids, **counts, ZONE_SHARE: shares})


def _attach_zone_shares(zones: pa.RecordBatch, csv_path: Path) -> pa.RecordBatch:
    types = {"LocationID": pa.int32(), ZONE_SHARE: pa.float64()}
    lookup = arrow_csv.read_csv(
        csv_path, convert_options=arrow_csv.ConvertOptions(include_columns=list(types), column_types=types)
    ).combine_chunks()
    if not lookup["LocationID"].combine_chunks().equals(zones.column("LocationID")):
        raise ValueError("The zone share CSV does not match the taxi-zone lookup IDs.")
    return zones.append_column(ZONE_SHARE, lookup[ZONE_SHARE].combine_chunks())


def _location_arrays(batch: pa.RecordBatch, zones: pa.RecordBatch) -> list[pa.Array]:
    features = []
    for id_column in LOCATION_IDS:
        if id_column not in batch.schema.names:
            features.extend(
                pa.repeat(pa.scalar(0, type=data_type), batch.num_rows) for data_type in LOCATION_ATTRIBUTES.values()
            )
            continue
        indexes = pc.index_in(batch.column(id_column), value_set=zones.column("LocationID"), skip_nulls=True)
        features.extend(pc.fill_null(pc.take(zones.column(name), indexes), 0) for name in LOCATION_ATTRIBUTES)
    return features


def _interval_indexes(timestamps: pd.Series, first_second: int) -> np.ndarray:
    seconds = timestamps.to_numpy(dtype="datetime64[s]").astype(np.int64)
    return (seconds - first_second) // INTERVAL_SECONDS


def _build_interval_table(merged: pq.ParquetFile) -> pa.Table:
    counts = {name: Counter() for name in EVENT_COUNTS.values()}
    for batch in merged.iter_batches(batch_size=config.CHUNK_ROWS, columns=list(EVENT_COUNTS)):
        for event, name in EVENT_COUNTS.items():
            indexes = _interval_indexes(raw_timestamps(batch, event).dropna(), 0)
            bins, frequencies = np.unique(indexes, return_counts=True)
            counts[name].update(dict(zip(bins, frequencies)))

    first_bin = min((min(tally) for tally in counts.values() if tally), default=0)
    last_bin = max((max(tally) for tally in counts.values() if tally), default=-1)
    seconds = np.arange(first_bin, last_bin + 1, dtype=np.int64) * INTERVAL_SECONDS
    starts = pa.array(seconds.astype("datetime64[s]").astype("datetime64[ms]"), type=pa.timestamp("ms"))
    columns = {INTERVAL_START: starts}
    for name, tally in counts.items():
        values = np.zeros(len(starts), dtype=np.int64)
        indexes = np.fromiter(tally, dtype=np.int64) - first_bin
        values[indexes] = np.fromiter(tally.values(), dtype=np.int64)
        columns[name] = values

    return pa.table(columns)


def _feature_arrays(
    request: pd.Series, first_second: int, counts: list[np.ndarray]
) -> list[pa.Array]:
    valid = request.notna().to_numpy()
    indexes = np.full(len(request), -1, dtype=np.int64)
    indexes[valid] = _interval_indexes(request[valid], first_second) - 1
    covered = (indexes >= 0) & (indexes < len(counts[0]))

    features = []
    for interval_counts in counts:
        previous = np.zeros(len(request), dtype=np.int64)
        previous[covered] = interval_counts[indexes[covered]]
        features.append(pa.array(previous, mask=~covered))

    return features


def _write_split_features(
    source: pq.ParquetFile,
    merged: pq.ParquetFile,
    writer: pq.ParquetWriter,
    schema: pa.Schema,
    intervals: pa.Table,
    zones: pa.RecordBatch,
) -> None:
    first_second = intervals[INTERVAL_START][0].value // 1000 if intervals.num_rows else 0
    counts = [intervals[name].to_numpy() for name in EVENT_COUNTS.values()]
    original_names = [name for name in source.schema_arrow.names if name not in REPLACED_COLUMNS]
    for batch, raw in _paired_batches(source, merged, None, [REQUEST_TIMESTAMP]):
        locations = _location_arrays(batch, zones)
        features = _feature_arrays(raw_timestamps(raw, REQUEST_TIMESTAMP), first_second, counts)
        columns = [*batch.select(original_names).columns, *locations, *features]
        writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))


def add_features(
    standardized_paths: dict[str, Path],
    merged_paths: dict[str, Path],
    output_paths: dict[str, Path],
    *,
    interval_path: Path,
    zone_lookup_path: Path,
    zone_shares_path: Path,
    reuse_existing: bool = False,
) -> dict[str, Path]:
    """Build matching feature files from the standardized and raw splits."""
    input_paths = [*standardized_paths.values(), *merged_paths.values()]
    paths = [*input_paths, *output_paths.values(), interval_path, zone_lookup_path, zone_shares_path]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Choose distinct paths for the feature inputs and outputs.")

    signatures = {path: io_part.file_signature(path) for path in input_paths}
    lookup_data = zone_lookup_path.read_bytes()
    with ExitStack() as inputs:
        merged = {split: inputs.enter_context(pq.ParquetFile(merged_paths[split])) for split in config.SPLITS}
        sources = {split: inputs.enter_context(pq.ParquetFile(standardized_paths[split])) for split in config.SPLITS}
        training_metadata = merged["train"].metadata.metadata or {}
        cutoff_keys = (VALIDATION_START_METADATA, TEST_START_METADATA)
        if any(key not in training_metadata for key in cutoff_keys):
            raise ValueError("The merged training file must record both split dates.")
        cutoffs = {key: training_metadata[key] for key in cutoff_keys}
        raw_all_signature = signatures[merged_paths["all"]]
        for split in config.SPLITS:
            source, raw = sources[split], merged[split]
            standardized = source.metadata.metadata or {}
            if (
                standardized.get(STANDARDIZED_METADATA) != STANDARDIZATION_VERSION
                or standardized.get(MERGED_INPUT_METADATA) != signatures[merged_paths[split]]
                or source.metadata.num_rows != raw.metadata.num_rows
            ):
                raise ValueError(f"The standardized {split} file must match its raw merge.")
            if split != "all":
                expected = {
                    **cutoffs, MERGED_ALL_INPUT_METADATA: raw_all_signature, SPLIT_METADATA: split.encode("ascii"),
                }
                raw_metadata = raw.metadata.metadata or {}
                if any(raw_metadata.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"The merged {split} file must match the full merge and split dates.")

        shared_metadata = {
            **cutoffs,
            FEATURES_METADATA: FEATURES_VERSION,
            ZONE_LOOKUP_METADATA: sha256(lookup_data).hexdigest().encode("ascii"),
            MERGED_ALL_INPUT_METADATA: raw_all_signature,
            b"tlc_feature_training_input": signatures[standardized_paths["train"]],
        }
        metadata = {
            split: {
                **shared_metadata,
                SPLIT_METADATA: split.encode("ascii"),
                MERGED_INPUT_METADATA: signatures[merged_paths[split]],
                b"tlc_feature_standardized_input": signatures[standardized_paths[split]],
            }
            for split in config.SPLITS
        }
        artifacts = {
            b"tlc_feature_interval_file": interval_path,
            b"tlc_feature_zone_shares_file": zone_shares_path,
        }
        if reuse_existing:
            cached = {split: io_part.cached_parquet_metadata(output_paths[split]) or {} for split in config.SPLITS}
            if all(
                cached[split].get(key) == value
                for split, values in metadata.items()
                for key, value in values.items()
            ) and all(path.is_file() and cached["all"].get(key) == io_part.file_signature(path)
                      for key, path in artifacts.items()):
                print_status(f"Reusing feature datasets in {output_paths['all'].parent}")
                return output_paths

        zones = _load_zone_lookup(lookup_data)
        intervals = _build_interval_table(merged["all"])
        cutoff = pd.Timestamp(cutoffs[VALIDATION_START_METADATA].decode("ascii"))
        shares = _build_zone_shares(sources["train"], merged["train"], zones, cutoff)
        schemas = {}
        for split, source in sources.items():
            original = [field for field in source.schema_arrow if field.name not in REPLACED_COLUMNS]
            schemas[split] = pa.schema([*original, *LOCATION_FIELDS, *FEATURE_FIELDS], metadata=metadata[split])

        with io_part.write_parquet(output_paths["all"], schemas["all"]) as all_writer:
            with ExitStack() as staged:
                staged_shares = staged.enter_context(io_part.atomic_output_path(zone_shares_path))
                arrow_csv.write_csv(shares, staged_shares)
                zones = _attach_zone_shares(zones, staged_shares)
                staged_intervals = staged.enter_context(io_part.atomic_output_path(interval_path))
                pq.write_table(intervals, staged_intervals, compression="zstd")
                artifact_signatures = {
                    b"tlc_feature_interval_file": io_part.file_signature(staged_intervals),
                    b"tlc_feature_zone_shares_file": io_part.file_signature(staged_shares),
                }
                writers = {"all": all_writer}
                for split in config.PARTITIONS:
                    writers[split] = staged.enter_context(io_part.write_parquet(output_paths[split], schemas[split]))
                for split, writer in writers.items():
                    _write_split_features(sources[split], merged[split], writer, schemas[split], intervals, zones)
                if any(io_part.file_signature(path) != signature for path, signature in signatures.items()):
                    raise RuntimeError("A feature input changed during processing. Run the pipeline again.")
                if zone_lookup_path.read_bytes() != lookup_data:
                    raise RuntimeError("The taxi-zone lookup changed during processing. Run the pipeline again.")
            all_writer.add_key_value_metadata(artifact_signatures)

        for split, source in sources.items():
            print_status(f"Saved {source.metadata.num_rows:,} engineered {split} trips to {output_paths[split]}")
    return output_paths


if __name__ == "__main__":
    add_features(
        config.STANDARDIZED_PARQUETS,
        config.MERGED_PARQUETS,
        config.WORKING_PARQUETS,
        interval_path=config.TRIP_COUNTS_PARQUET,
        zone_lookup_path=config.TAXI_ZONE_LOOKUP,
        zone_shares_path=config.ZONE_SHARES_CSV,
        reuse_existing=config.REUSE_FEATURE_ENGINEERING,
    )
