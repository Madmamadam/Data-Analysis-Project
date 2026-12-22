"""Add taxi-zone and previous-interval features to one trip dataset."""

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
FEATURES_VERSION = b"8"
ZONE_LOOKUP_METADATA = b"tlc_feature_zone_lookup"
ZONE_SHARES_METADATA = b"tlc_feature_zone_shares_file"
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
    standardized_path: Path,
    merged_path: Path,
    output_path: Path,
    *,
    interval_path: Path,
    zone_lookup_path: Path,
    zone_shares_path: Path | None = None,
    training_zone_shares_path: Path | None = None,
) -> Path:
    """Add features to one dataset and fit or apply the training zone shares."""
    if (zone_shares_path is None) == (training_zone_shares_path is None):
        raise ValueError("Provide either an output for fitting zone shares or an existing training zone-share CSV.")
    shares_path = zone_shares_path if zone_shares_path is not None else training_zone_shares_path
    paths = (standardized_path, merged_path, output_path, interval_path, zone_lookup_path, shares_path)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Choose distinct paths for the feature inputs and outputs.")

    input_paths = [standardized_path, merged_path]
    if training_zone_shares_path is not None:
        input_paths.append(training_zone_shares_path)
    signatures = {path: io_part.file_signature(path) for path in input_paths}
    lookup_data = zone_lookup_path.read_bytes()
    with pq.ParquetFile(standardized_path) as source, pq.ParquetFile(merged_path) as merged:
        standardized = source.metadata.metadata or {}
        raw_metadata = merged.metadata.metadata or {}
        if (
            standardized.get(STANDARDIZED_METADATA) != STANDARDIZATION_VERSION
            or standardized.get(MERGED_INPUT_METADATA) != signatures[merged_path]
            or source.metadata.num_rows != merged.metadata.num_rows
        ):
            raise ValueError("The standardized dataset must match its raw merge.")
        role = raw_metadata.get(SPLIT_METADATA, b"all")
        if zone_shares_path is not None and role != b"train":
            raise ValueError("Fit zone shares on the raw training split.")
        metadata = {
            FEATURES_METADATA: FEATURES_VERSION,
            ZONE_LOOKUP_METADATA: sha256(lookup_data).hexdigest().encode("ascii"),
            SPLIT_METADATA: role,
            MERGED_ALL_INPUT_METADATA: raw_metadata.get(MERGED_ALL_INPUT_METADATA, signatures[merged_path]),
            MERGED_INPUT_METADATA: signatures[merged_path],
            b"tlc_feature_standardized_input": signatures[standardized_path],
        }
        for key in (VALIDATION_START_METADATA, TEST_START_METADATA):
            if key in raw_metadata:
                metadata[key] = raw_metadata[key]
        artifacts = {
            b"tlc_feature_interval_file": interval_path,
            ZONE_SHARES_METADATA: shares_path,
        }
        if config.REUSE_FEATURE_ENGINEERING:
            cached = io_part.cached_parquet_metadata(output_path) or {}
            if all(cached.get(key) == value for key, value in metadata.items()) and all(
                path.is_file() and cached.get(key) == io_part.file_signature(path)
                for key, path in artifacts.items()
            ):
                print_status(f"Reusing engineered features: {output_path}")
                return output_path

        zones = _load_zone_lookup(lookup_data)
        intervals = _build_interval_table(merged)
        original = [field for field in source.schema_arrow if field.name not in REPLACED_COLUMNS]
        schema = pa.schema([*original, *LOCATION_FIELDS, *FEATURE_FIELDS], metadata=metadata)

        with io_part.write_parquet(output_path, schema) as writer, ExitStack() as staged:
            if zone_shares_path is not None:
                cutoff = pd.Timestamp(raw_metadata[VALIDATION_START_METADATA].decode("ascii"))
                shares = _build_zone_shares(source, merged, zones, cutoff)
                shares_path = staged.enter_context(io_part.atomic_output_path(zone_shares_path))
                arrow_csv.write_csv(shares, shares_path)
            zones = _attach_zone_shares(zones, shares_path)
            staged_intervals = staged.enter_context(io_part.atomic_output_path(interval_path))
            pq.write_table(intervals, staged_intervals, compression="zstd")
            writer.add_key_value_metadata({
                b"tlc_feature_interval_file": io_part.file_signature(staged_intervals),
                ZONE_SHARES_METADATA: io_part.file_signature(shares_path),
            })
            _write_split_features(source, merged, writer, schema, intervals, zones)
            if any(io_part.file_signature(path) != signature for path, signature in signatures.items()):
                raise RuntimeError("A feature input changed during processing. Run the pipeline again.")
            if zone_lookup_path.read_bytes() != lookup_data:
                raise RuntimeError("The taxi-zone lookup changed during processing. Run the pipeline again.")

        print_status(f"Saved {source.metadata.num_rows:,} engineered trips to {output_path}")
    return output_path
