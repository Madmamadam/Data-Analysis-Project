"""Write benchmark evidence, aligned predictions, and training-only graphics."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.figure import Figure
from threadpoolctl import threadpool_limits

import config
import io_part
from console import print_status
from merge_part import SPLIT_METADATA
from phase3_data import AUDIT_METADATA, SUPPORT, TARGET, TIME, ZONE
from phase3_models import make_features, predict


def write_json(path: Path, data: dict) -> Path:
    with io_part.atomic_output_path(path) as staged:
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def save_frozen_models(output_dir: Path, models: dict, selection: dict) -> Path:
    with io_part.atomic_output_path(output_dir / "models.joblib") as staged:
        joblib.dump(models, staged, compress=3)
    return write_json(output_dir / "selection.json", selection)


def eligibility(path: Path) -> dict:
    return json.loads(pq.read_metadata(path).metadata[AUDIT_METADATA])


def _block_bootstrap(blocks: np.ndarray, errors: dict[str, np.ndarray], selected: str, baseline: str) -> dict:
    labels, block_index = np.unique(blocks, return_inverse=True)
    counts = np.bincount(block_index)
    rng = np.random.default_rng(config.PHASE3.seed)
    draws = rng.integers(len(labels), size=(config.PHASE3.bootstrap_draws, len(labels)))
    sizes = counts[draws].sum(axis=1)
    per_model, intervals = {}, {}
    for model, error in errors.items():
        sums = np.bincount(block_index, weights=np.abs(error))
        per_model[model] = sums[draws].sum(axis=1) / sizes
        intervals[model] = np.quantile(per_model[model], [0.025, 0.975]).tolist()
    difference = per_model[selected] - per_model[baseline]
    return {
        "blocks": len(labels), "mae_95_percent": intervals,
        "selected_minus_baseline_mae_95_percent": np.quantile(difference, [0.025, 0.975]).tolist(),
    }


def evaluate(models: dict, selection: dict, input_path: Path, output_dir: Path, split: str) -> dict:
    """Score each frozen family on the same eligible examples and publish the evidence."""
    signature = io_part.file_signature(input_path)
    with pq.ParquetFile(input_path) as source:
        footer = source.metadata.metadata or {}
        if (
            split not in ("validation", "test")
            or footer.get(SPLIT_METADATA) != split.encode("ascii")
            or footer.get(b"phase3_task") != selection["task"].encode("ascii")
        ):
            raise ValueError(f"Expected a {split} dataset for {selection['task']}.")
        frame = source.read().to_pandas()
    predictions = frame.copy()
    features = make_features(frame)
    actual = frame[TARGET].to_numpy(dtype=np.float64)
    centered = actual - actual.mean()
    total_variation = np.dot(centered, centered)
    metrics, residuals = {}, {}
    with threadpool_limits(limits=config.PHASE3.threads):
        for name, model in models.items():
            values = predict(model, features)
            error = values - actual
            predictions[name] = values
            squared = np.dot(error, error)
            metrics[name] = {
                "rows": len(actual),
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(squared / len(actual))),
                "r2": float(1 - squared / total_variation) if total_variation > 0 else None,
                "mean_error": float(error.mean()),
            }
            residuals[name] = error

    diagnostics = pd.DataFrame({ZONE: frame[ZONE], "hour": frame[TIME].dt.hour})
    for name, errors in residuals.items():
        diagnostics[name] = np.abs(errors)
    grouping = [ZONE, "hour"]
    if SUPPORT in frame:
        diagnostics["trip_support"] = pd.cut(
            frame[SUPPORT], [0, 1, 5, np.inf], labels=["1", "2–5", "6+"], ordered=True,
        )
        grouping.append("trip_support")
    group_tables = []
    for column in grouping:
        grouped = diagnostics.groupby(column, observed=True)
        table = grouped[list(models)].mean().rename_axis("value").reset_index()
        table.insert(0, "group", column)
        table.insert(2, "examples", grouped.size().to_numpy())
        group_tables.append(table)
    with io_part.atomic_output_path(output_dir / f"{split}_subgroups.csv") as staged:
        pd.concat(group_tables, ignore_index=True).to_csv(staged, index=False)
    with io_part.atomic_output_path(output_dir / f"{split}_predictions.parquet") as staged:
        predictions.to_parquet(staged, index=False, compression="zstd")

    if signature != io_part.file_signature(input_path):
        raise RuntimeError("The benchmark data changed during evaluation.")
    days = frame[TIME].to_numpy(dtype="datetime64[D]")
    weeks = (days.astype(np.int64) + 3) // 7  # Monday-aligned local calendar weeks.
    result = {
        "task": selection["task"], "split": split, "selected": selection["selected"], "metrics": metrics,
        "eligibility": json.loads(footer[AUDIT_METADATA]),
        "evaluation_source": {
            "dataset_signature": signature.decode("ascii"),
            "raw_signature": footer[b"phase3_raw_input"].decode("ascii"),
        },
        "bootstrap": _block_bootstrap(days, residuals, selection["selected"], selection["baseline"]),
        "week_bootstrap": _block_bootstrap(weeks, residuals, selection["selected"], selection["baseline"]),
    }
    write_json(output_dir / f"{split}_metrics.json", result)
    print_status(f"{selection['task']} {split} results saved to {output_dir}", flush=True)
    return result


def _save_figure(figure: Figure, path: Path) -> None:
    with io_part.atomic_output_path(path) as staged:
        figure.savefig(staged, format="png", dpi=180)


def plot_earnings_exploration(train_path: Path, zone_lookup_path: Path, output_dir: Path) -> Path:
    """Plot the distribution and zone-hour extrema using training examples."""
    frame = pq.read_table(train_path).to_pandas()
    frame["hour"] = frame[TIME].dt.hour
    names = pd.read_csv(zone_lookup_path).set_index("LocationID")["Zone"]
    top_zones = frame.groupby(ZONE)[SUPPORT].sum().nlargest(24).index
    extrema = frame.groupby([ZONE, "hour"])[TARGET].agg(["min", "max", "count"])
    with io_part.atomic_output_path(output_dir / "earnings_training_extrema.csv") as staged:
        extrema.to_csv(staged)
    figure = Figure(figsize=(13, 8), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    grids = [extrema[name].unstack().reindex(index=top_zones, columns=range(24)) for name in ("min", "max")]
    lower = float(grids[0].min().min())
    upper = float(grids[1].max().max())
    for axis, grid, label in zip(axes, grids, ("Minimum", "Maximum"), strict=True):
        heat = axis.imshow(grid, aspect="auto", interpolation="nearest", vmin=lower, vmax=upper, cmap="viridis")
        axis.set_xticks(range(0, 24, 2))
        axis.set_xlabel("Local pickup hour")
        axis.set_title(label)
    axes[0].set_yticks(range(len(top_zones)), [f"{zone} {names.get(zone, '')}" for zone in top_zones], fontsize=7)
    figure.colorbar(heat, ax=list(axes), label="Trimmed mean driver pay rate ($/h)")
    figure.suptitle("Training earnings extrema across dates, busiest 24 pickup zones")
    _save_figure(figure, output_dir / "earnings_training_heatmaps.png")

    zone = int(top_zones[0])
    subset = frame.loc[frame[ZONE].eq(zone)]
    hour = int(subset.groupby("hour")[SUPPORT].sum().idxmax())
    cohort = subset.loc[subset["hour"].eq(hour), TARGET]
    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    axes.hist(cohort, bins=32, color="#286c86", edgecolor="white")
    axes.set(title=f"{names.get(zone, zone)} at {hour:02d}:00, training dates",
             xlabel="Trimmed mean driver pay rate ($/h)", ylabel="Zone-hours")
    _save_figure(figure, output_dir / "earnings_training_distribution.png")
    return write_json(output_dir / "exploration.json", {
        "zone": zone, "zone_name": str(names.get(zone, zone)), "hour": hour, "zone_hours": len(cohort),
        "distribution_min": float(cohort.min()), "distribution_max": float(cohort.max()),
        "distribution_median": float(cohort.median()), "heatmap_zones": top_zones.tolist(),
    })
