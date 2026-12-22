# Version 2.0
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config
import io_part
from console import print_status
from standardize_part import DROPOFF_TIMESTAMP, raw_timestamps

INPUT_METADATA_PREFIX = b"tlc_merge_input:"
INPUT_ORDER_METADATA = b"tlc_merge_input_order"
VALIDATION_START_METADATA = b"tlc_validation_start_date"
TEST_START_METADATA = b"tlc_test_start_date"
SPLIT_METADATA = b"tlc_dropoff_split"
MERGED_ALL_INPUT_METADATA = b"tlc_split_merged_all_input"


def _input_key(name: str) -> bytes:
    return INPUT_METADATA_PREFIX + name.encode("utf-8")


def _inputs_match(
    sources: dict[str, Path], merged_path: Path, metadata: dict[bytes, bytes], input_order: bytes
) -> bool:
    if metadata.get(INPUT_ORDER_METADATA, input_order) != input_order:
        return False
    merged_time = merged_path.stat().st_mtime_ns
    for name, source in sources.items():
        if not source.is_file():
            continue  # A cached merge can be used when the original CSVs are unavailable.
        signature = metadata.get(_input_key(name))
        if signature is None:
            # Older merges have no source signatures. Check the available CSV timestamps.
            if source.stat().st_mtime_ns > merged_time:
                return False
        elif signature != io_part.file_signature(source):
            return False
    return True


def merge_csvs(
    csv_2024: Path, csv_2025: Path, csv_2026: Path, merged_path: Path, *, legacy_path: Path | None = None,
) -> Path:
    """Write the original CSV values to one Parquet, or reuse the existing merge."""
    sources = {path.name: path for path in (csv_2024, csv_2025, csv_2026)}
    if len(sources) != 3 or merged_path.resolve() in {path.resolve() for path in sources.values()}:
        raise ValueError("Choose three distinct input CSV names and a separate output Parquet.")
    input_order = b"\0".join(name.encode("utf-8") for name in sources)
    if config.REUSE_MERGED_PARQUET:
        metadata = io_part.cached_parquet_metadata(merged_path)
        if metadata is not None and _inputs_match(sources, merged_path, metadata, input_order):
            print_status(f"Reusing merged Parquet: {merged_path}")
            return merged_path
        if legacy_path is not None:
            metadata = io_part.cached_parquet_metadata(legacy_path)
            if metadata is not None and _inputs_match(sources, legacy_path, metadata, input_order):
                signature = io_part.file_signature(legacy_path)
                with io_part.atomic_output_path(merged_path) as staged_path:
                    copyfile(legacy_path, staged_path)
                    if io_part.file_signature(legacy_path) != signature:
                        raise RuntimeError("The cached merge changed during migration. Run the pipeline again.")
                print_status(f"Copied the existing merge to {merged_path}")
                return merged_path

    signatures = {_input_key(name): io_part.file_signature(path) for name, path in sources.items()}
    headers = {name: io_part.read_csv_header(path) for name, path in sources.items()}
    # Use the 2025 column order first and append only new column names.
    columns = headers[csv_2025.name] + headers[csv_2024.name] + headers[csv_2026.name]
    columns = list(dict.fromkeys(columns))
    schema = pa.schema([(name, pa.string()) for name in columns])

    rows_from_2024 = 0
    with io_part.write_parquet(merged_path, schema) as writer:
        for name, path in sources.items():
            print_status(f"Reading {name}", flush=True)
            with io_part.read_csv_chunks(path, config.CHUNK_ROWS) as chunks:
                for chunk in chunks:
                    aligned = chunk.reindex(columns=columns, fill_value="")
                    table = pa.Table.from_pandas(
                        aligned, schema=schema, preserve_index=False
                    )
                    writer.write_table(table)
                    if name == csv_2024.name:
                        rows_from_2024 += len(chunk)
        # The 2024 rows come first. Record their count in the footer for standardization.
        if any(signatures[_input_key(name)] != io_part.file_signature(path) for name, path in sources.items()):
            raise RuntimeError("A source CSV changed during the merge. Run the pipeline again.")
        writer.add_key_value_metadata({
            **signatures,
            INPUT_ORDER_METADATA: input_order,
            config.ROWS_2024_METADATA: str(rows_from_2024),
        })
    print_status(f"Merged Parquet saved: {merged_path}")
    return merged_path


def split_merged(
    merged_path: Path, *, train_path: Path, validation_path: Path, test_path: Path,
) -> dict[str, Path]:
    """Partition the raw merge by local trip completion time in original row order."""
    validation_start, test_start = config.VALIDATION_START, config.TEST_START
    if validation_start >= test_start:
        raise ValueError("The validation start date must precede the test start date.")
    paths = {"train": train_path, "validation": validation_path, "test": test_path}
    if len({path.resolve() for path in (merged_path, *paths.values())}) != 4:
        raise ValueError("Choose distinct paths for the merged Parquets.")

    signature = io_part.file_signature(merged_path)
    shared = {
        MERGED_ALL_INPUT_METADATA: signature,
        VALIDATION_START_METADATA: validation_start.isoformat().encode("ascii"),
        TEST_START_METADATA: test_start.isoformat().encode("ascii"),
    }
    metadata = {split: {**shared, SPLIT_METADATA: split.encode("ascii")} for split in paths}
    if config.REUSE_MERGED_PARQUET:
        cached = {split: io_part.cached_parquet_metadata(path) or {} for split, path in paths.items()}
        if all(all(cached[split].get(key) == value for key, value in values.items())
               for split, values in metadata.items()):
            print_status(f"Reusing train, validation, and test splits for {merged_path}")
            return paths

    validation_cutoff, test_cutoff = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    counts = dict.fromkeys(paths, 0)
    rows_from_2024 = dict.fromkeys(paths, 0)
    with pq.ParquetFile(merged_path) as merged, ExitStack() as stack:
        leading_2024 = int((merged.metadata.metadata or {}).get(config.ROWS_2024_METADATA, b"0"))
        writers = {
            split: stack.enter_context(io_part.write_parquet(paths[split], merged.schema_arrow.with_metadata(values)))
            for split, values in metadata.items()
        }
        for batch in merged.iter_batches(batch_size=config.CHUNK_ROWS):
            dropoff = raw_timestamps(batch, DROPOFF_TIMESTAMP)
            masks = {
                "train": dropoff.lt(validation_cutoff),
                "validation": dropoff.ge(validation_cutoff) & dropoff.lt(test_cutoff),
                "test": dropoff.ge(test_cutoff),
            }
            for split, mask in masks.items():
                rows_from_2024[split] += int(mask.iloc[:leading_2024].sum())
                selected = batch.filter(pa.array(mask))
                if selected.num_rows:
                    writers[split].write_batch(selected)
                    counts[split] += selected.num_rows
            leading_2024 = max(0, leading_2024 - batch.num_rows)

        if signature != io_part.file_signature(merged_path):
            raise RuntimeError("The merged Parquet changed during splitting. Run the pipeline again.")
        for split, writer in writers.items():
            writer.add_key_value_metadata({config.ROWS_2024_METADATA: str(rows_from_2024[split])})
        unassigned = merged.metadata.num_rows - sum(counts.values())

    for split, count in counts.items():
        print_status(f"Saved {count:,} {split} trips to {paths[split]}")
    if unassigned:
        print_status(f"Kept {unassigned:,} trips with invalid or missing drop-off times in {merged_path} only")
    return paths
