"""Build separate request-time and zone-hour benchmark datasets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config
import io_part
from console import print_status
from merge_part import SPLIT_METADATA, TEST_START_METADATA, VALIDATION_START_METADATA
from standardize_part import DROPOFF_TIMESTAMP, PICKUP_TIMESTAMP, REQUEST_TIMESTAMP, raw_timestamps

DATA_VERSION = b"1"
AUDIT_METADATA = b"phase3_eligibility"
ZONE = "zone"
TIME = "prediction_time"
TARGET = "target"
SUPPORT = "trips"
HOUR_NS = 3_600_000_000_000
WAIT_SCHEMA = pa.schema([
    (TIME, pa.timestamp("ns")), (ZONE, pa.int16()), ("provider", pa.string()), (TARGET, pa.float32()),
])
EARNINGS_SCHEMA = pa.schema([
    (TIME, pa.timestamp("ns")), (ZONE, pa.int16()), (SUPPORT, pa.int32()), (TARGET, pa.float64()),
])
WAIT_COLUMNS = (REQUEST_TIMESTAMP, PICKUP_TIMESTAMP, DROPOFF_TIMESTAMP, "PULocationID", "hvfhs_license_num")
EARNINGS_COLUMNS = (PICKUP_TIMESTAMP, DROPOFF_TIMESTAMP, "PULocationID", "driver_pay", "trip_time")


def _time_bounds(footer: dict[bytes, bytes], settings: config.Phase3Settings) -> tuple[pd.Timestamp | None, pd.Timestamp]:
    cutoffs = {
        VALIDATION_START_METADATA: config.VALIDATION_START.isoformat().encode("ascii"),
        TEST_START_METADATA: config.TEST_START.isoformat().encode("ascii"),
    }
    if any(footer.get(key) != value for key, value in cutoffs.items()):
        raise ValueError("Rebuild the raw splits using the current chronological cutoffs.")
    if not config.VALIDATION_START < config.TEST_START < settings.observation_end:
        raise ValueError("Validation, test, and observation end dates must be strictly increasing.")
    bounds = {
        b"train": (None, config.VALIDATION_START),
        b"validation": (config.VALIDATION_START, config.TEST_START),
        b"test": (config.TEST_START, settings.observation_end),
    }
    role = footer.get(SPLIT_METADATA)
    if role not in bounds:
        raise ValueError("Expected one raw train, validation, or test Parquet with a split role.")
    first, end = bounds[role]
    return pd.Timestamp(first) if first is not None else None, pd.Timestamp(end)


def _utc(local: pd.Series, timezone: str) -> pd.Series:
    return local.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


def _number(batch: pa.RecordBatch, column: str) -> pd.Series:
    return pd.to_numeric(batch.column(column).to_pandas(), errors="coerce")


def _zones(batch: pa.RecordBatch) -> pd.Series:
    zone = _number(batch, "PULocationID")
    return zone.where(zone.between(1, 263) & zone.mod(1).eq(0), 0).astype("int16")


def _starts_in_period(time: pd.Series, start: pd.Timestamp | None, end: pd.Timestamp) -> pd.Series:
    mask = time.lt(end)
    if start is not None:
        mask &= time.ge(start)
    return mask


def _wait_batches(batches, schema, start, end, settings, audit):
    for batch in batches:
        request = raw_timestamps(batch, REQUEST_TIMESTAMP)
        request_utc = _utc(request, settings.timezone)
        pickup_utc = _utc(raw_timestamps(batch, PICKUP_TIMESTAMP), settings.timezone)
        dropoff = raw_timestamps(batch, DROPOFF_TIMESTAMP)
        dropoff_utc = _utc(dropoff, settings.timezone)
        in_period = _starts_in_period(request, start, end) & dropoff.lt(end)
        ordered = request_utc.notna() & request_utc.le(pickup_utc) & pickup_utc.le(dropoff_utc)
        keep = in_period & ordered
        minutes = (pickup_utc[keep] - request_utc[keep]).dt.total_seconds() / 60
        provider = batch.column("hvfhs_license_num").to_pandas().fillna("").str.strip()
        provider = provider.where(provider.isin(("HV0002", "HV0003", "HV0004", "HV0005")), "unknown")
        flags = _zones(batch)[keep]
        audit["outside_window"] += int((~in_period).sum())
        audit["invalid_or_ambiguous_time"] += int((in_period & ~ordered).sum())
        audit["eligible_trips"] += int(keep.sum())
        audit["unknown_zone"] += int(flags.eq(0).sum())
        yield pa.RecordBatch.from_pandas(pd.DataFrame({
            TIME: request[keep], ZONE: flags, "provider": provider[keep], TARGET: minutes.astype("float32"),
        }), schema=schema, preserve_index=False)


def _trimmed_groups(keys: np.ndarray, rates: np.ndarray, trim: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average each sorted group after removing fractional mass at both tails."""
    if len(keys) == 0:
        return keys, np.array([], dtype=np.int32), rates
    order = np.lexsort((rates, keys))
    keys, values = keys[order], rates[order]
    first = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    end = np.r_[first[1:], len(values)]
    count = end - first
    cumulative = np.r_[0.0, np.cumsum(values, dtype="float64")]

    def integral(position: np.ndarray) -> np.ndarray:
        i = position.astype(np.int64)
        return cumulative[i] + (position - i) * values[np.minimum(i, len(values) - 1)]

    mass = trim * count
    trimmed = (integral(end - mass) - integral(first + mass)) / (count - 2 * mass)
    return keys[first], count.astype(np.int32), trimmed


def _earnings_table(batches, schema, start, end, settings, audit):
    if not (0 <= settings.trim_each_tail < 0.5 and settings.earnings_max_trip_hours > 0):
        raise ValueError("Invalid trim or maximum trip duration.")
    maturity = pd.Timedelta(hours=settings.earnings_max_trip_hours)
    end_utc = end.tz_localize(settings.timezone).tz_convert("UTC")
    key_batches, rate_batches = [], []
    for batch in batches:
        pickup = raw_timestamps(batch, PICKUP_TIMESTAMP)
        dropoff = raw_timestamps(batch, DROPOFF_TIMESTAMP)
        pickup_utc = _utc(pickup, settings.timezone)
        elapsed = _utc(dropoff, settings.timezone) - pickup_utc
        hour = pickup.dt.floor("h")
        hour_utc = _utc(hour, settings.timezone)
        # A complete one-hour cohort of eligible trips can mature before its split ends.
        mature = (hour_utc + pd.Timedelta(hours=1) + maturity).le(end_utc)
        in_period = _starts_in_period(hour, start, end) & dropoff.lt(end) & mature
        zone = _zones(batch)
        seconds = _number(batch, "trip_time")
        pay = _number(batch, "driver_pay")
        valid = (
            elapsed.gt(pd.Timedelta(0)) & elapsed.le(maturity) & zone.gt(0)
            & np.isfinite(pay) & pay.ge(0) & seconds.gt(0) & seconds.le(maturity.total_seconds())
        )
        keep = in_period & valid
        if keep.any():
            rate = 60 * pay[keep] / (seconds[keep] / 60 + settings.earnings_overhead_minutes)
            key = hour[keep].astype("int64").to_numpy() // HOUR_NS * 1000 + zone[keep].to_numpy()
            key_batches.append(key)
            rate_batches.append(rate.to_numpy(dtype=np.float64))
        audit["outside_window_or_immature"] += int((~in_period).sum())
        audit["invalid_time_zone_pay_or_duration"] += int((in_period & ~valid).sum())
        audit["eligible_trips"] += int(keep.sum())
    keys = np.concatenate(key_batches) if key_batches else np.array([], dtype=np.int64)
    rates = np.concatenate(rate_batches) if rate_batches else np.array([], dtype=np.float64)
    del key_batches, rate_batches
    keys, count, trimmed = _trimmed_groups(keys, rates, settings.trim_each_tail)
    return pa.Table.from_arrays([
        pa.array((keys // 1000 * HOUR_NS).astype("datetime64[ns]")),
        pa.array((keys % 1000).astype(np.int16)), pa.array(count), pa.array(trimmed),
    ], schema=schema)


def prepare_dataset(raw_path: Path, output_path: Path, task: str) -> Path:
    """Write one task's dataset for the supplied raw split."""
    if raw_path.resolve() == output_path.resolve():
        raise ValueError("Choose distinct raw and benchmark dataset paths.")
    settings = config.PHASE3
    if task == "pickup_wait":
        columns, fields = WAIT_COLUMNS, WAIT_SCHEMA
    elif task == "earnings":
        columns, fields = EARNINGS_COLUMNS, EARNINGS_SCHEMA
    else:
        raise ValueError(f"Unknown prediction task {task!r}.")
    signature = io_part.file_signature(raw_path)
    with pq.ParquetFile(raw_path) as source:
        footer = source.metadata.metadata or {}
        start, end = _time_bounds(footer, settings)
        missing = set(columns) - set(source.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing columns in {raw_path}: {sorted(missing)}")
        metadata = {
            b"phase3_version": DATA_VERSION,
            b"phase3_task": task.encode("ascii"),
            b"phase3_raw_input": signature,
            b"phase3_label_settings": json.dumps({
                "timezone": settings.timezone, "observation_end": settings.observation_end.isoformat(),
                "duration_cap_hours": settings.earnings_max_trip_hours, "trim": settings.trim_each_tail,
                "overhead_minutes": settings.earnings_overhead_minutes,
            }, sort_keys=True).encode("ascii"),
            **{key: footer[key] for key in (SPLIT_METADATA, VALIDATION_START_METADATA, TEST_START_METADATA)},
        }
        cached = io_part.cached_parquet_metadata(output_path) or {}
        if config.support_reuse and all(cached.get(key) == value for key, value in metadata.items()):
            print_status(f"Reusing {output_path.name}")
            return output_path

        schema = fields.with_metadata(metadata)
        batches = source.iter_batches(batch_size=config.CHUNK_ROWS, columns=columns)
        audit = {"raw_rows": source.metadata.num_rows, "eligible_trips": 0}
        with io_part.write_parquet(output_path, schema) as writer:
            if task == "pickup_wait":
                audit.update(outside_window=0, invalid_or_ambiguous_time=0, unknown_zone=0)
                for batch in _wait_batches(batches, schema, start, end, settings, audit):
                    if batch.num_rows:
                        writer.write_batch(batch)
                rows = audit["eligible_trips"]
            else:
                audit.update(outside_window_or_immature=0, invalid_time_zone_pay_or_duration=0)
                hourly = _earnings_table(batches, schema, start, end, settings, audit)
                writer.write_table(hourly, row_group_size=config.CHUNK_ROWS)
                rows = hourly.num_rows
            if signature != io_part.file_signature(raw_path):
                raise RuntimeError("The raw input changed while building the benchmark dataset.")
            if not rows:
                raise ValueError(f"No eligible {task} samples in {raw_path}.")
            audit["examples"] = rows
            writer.add_key_value_metadata({AUDIT_METADATA: json.dumps(audit)})
    print_status(f"Saved {rows:,} {task} examples to {output_path.name}", flush=True)
    return output_path
