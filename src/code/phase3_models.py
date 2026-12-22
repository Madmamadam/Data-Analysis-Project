"""Fit the Phase 3 comparisons and select hyperparameters on validation MAE."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from threadpoolctl import threadpool_limits

import config
from console import print_status
from merge_part import SPLIT_METADATA, TEST_START_METADATA, VALIDATION_START_METADATA
from phase3_data import TARGET, TIME, ZONE

CALENDAR = ("hour_sin", "hour_cos", "hour_sin_2", "hour_cos_2", "weekday_sin", "weekday_cos", "month_sin", "month_cos")


@dataclass
class HistoricalBaseline:
    levels: list[tuple[list[str], pd.Series]]
    fallback: float
    prior_year: bool

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if self.prior_year:
            features = features.assign(year=features["year"] - 1)
        result = np.full(len(features), np.nan)
        for keys, values in self.levels:
            missing = np.flatnonzero(np.isnan(result))
            if not len(missing):
                break
            query = features.iloc[missing]
            index = pd.MultiIndex.from_frame(query[keys]) if len(keys) > 1 else pd.Index(query[keys[0]])
            result[missing] = values.reindex(index).to_numpy()
        return np.nan_to_num(result, nan=self.fallback)


def _read_sample(path: Path, limit: int, seed: int) -> pd.DataFrame:
    with pq.ParquetFile(path) as source:
        count = source.metadata.num_rows
        if count <= limit:
            return source.read().to_pandas()
        selected = np.sort(np.random.default_rng(seed).choice(count, limit, replace=False))
        batches, offset = [], 0
        for batch in source.iter_batches(batch_size=config.CHUNK_ROWS):
            left, right = selected.searchsorted([offset, offset + batch.num_rows])
            if right > left:
                batches.append(batch.take(pa.array(selected[left:right] - offset)))
            offset += batch.num_rows
    return pa.Table.from_batches(batches).to_pandas()


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive inference inputs from the local prediction time and its known fields."""
    time = frame[TIME].dt
    features = pd.DataFrame({
        ZONE: frame[ZONE], "year": time.year, "month": time.month, "hour": time.hour,
        "weekday": time.dayofweek,
    }, index=frame.index)
    if "provider" in frame:
        features["provider"] = frame["provider"]
    hour = time.hour + time.minute / 60
    angles = {
        "hour": hour * (2 * np.pi / 24),
        "hour_2": hour * (4 * np.pi / 24),
        "weekday": time.dayofweek * (2 * np.pi / 7),
        "month": (time.month - 1) * (2 * np.pi / 12),
    }
    for name, angle in angles.items():
        suffix = "_2" if name == "hour_2" else ""
        key = "hour" if suffix else name
        features[f"{key}_sin{suffix}"] = np.sin(angle).astype("float32")
        features[f"{key}_cos{suffix}"] = np.cos(angle).astype("float32")
    return features


def _historical_baseline(training: pd.DataFrame, task: str, minimum: int) -> HistoricalBaseline:
    features = make_features(training)[[ZONE, "year", "month", "hour", "weekday"]].assign(target=training[TARGET])
    earnings = task == "earnings"
    if earnings:
        levels = [["year", ZONE, "month", "hour"], ["year", ZONE, "hour"], ["year", "hour"], ["year"]]
        reducer = "mean"
    else:
        levels = [[ZONE, "weekday", "hour"], [ZONE, "hour"], [ZONE], ["hour"]]
        reducer = "median"
    tables = []
    for keys in levels:
        stats = features.groupby(keys, observed=True)[TARGET].agg(["size", reducer])
        tables.append((keys, stats.loc[stats["size"].ge(minimum), reducer]))
    return HistoricalBaseline(tables, float(training[TARGET].agg(reducer)), earnings)


def _ridge(task: str, alpha: float):
    categories = [ZONE, "provider"] if task == "pickup_wait" else [ZONE]
    transform = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), categories),
        ("calendar", "passthrough", list(CALENDAR)),
    ], sparse_threshold=1.0)
    return make_pipeline(transform, Ridge(alpha=alpha, solver="lsqr"))


def _boosting(task: str, features: pd.DataFrame, iterations: int, leaves: int, *, use_zone: bool = True):
    categories = [ZONE] if use_zone else []
    if task == "pickup_wait":
        categories.append("provider")
    # One histogram bin is reserved for missing values. Fit category vocabularies on train only.
    vocabularies = [sorted(features[name].value_counts().head(250).index) for name in categories]
    transform = ColumnTransformer([
        ("categorical", OrdinalEncoder(categories=vocabularies, handle_unknown="use_encoded_value", unknown_value=-1),
         categories),
        ("calendar", "passthrough", list(CALENDAR)),
    ])
    model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.1, max_iter=iterations, max_leaf_nodes=leaves,
        l2_regularization=1.0, early_stopping=False, categorical_features=list(range(len(categories))),
        random_state=config.PHASE3.seed,
    )
    return make_pipeline(transform, model)


def predict(model, features: pd.DataFrame) -> np.ndarray:
    values = np.asarray(model.predict(features), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("A model produced nonfinite predictions.")
    return np.maximum(values, 0)


def fit_comparison(train_path: Path, validation_path: Path, task: str) -> tuple[dict, dict]:
    """Compare train-fitted candidates on validation and return the frozen model set."""
    settings = config.PHASE3
    if train_path.resolve() == validation_path.resolve():
        raise ValueError("Training and validation paths must differ.")
    train_metadata = pq.read_metadata(train_path).metadata or {}
    validation_metadata = pq.read_metadata(validation_path).metadata or {}
    if (
        train_metadata.get(SPLIT_METADATA) != b"train"
        or validation_metadata.get(SPLIT_METADATA) != b"validation"
        or train_metadata.get(b"phase3_task") != task.encode("ascii")
        or any(train_metadata.get(key) != validation_metadata.get(key) for key in (
            VALIDATION_START_METADATA, TEST_START_METADATA, b"phase3_task", b"phase3_label_settings",
        ))
    ):
        raise ValueError("Use matching training and validation datasets for this task.")
    training = _read_sample(train_path, settings.fit_rows, settings.seed)
    validation = pq.read_table(validation_path).to_pandas()
    train_features, val_features = make_features(training), make_features(validation)
    y_train = training[TARGET].to_numpy(dtype=np.float64)
    y_validation = validation[TARGET].to_numpy(dtype=np.float64)
    baseline_name = "prior_year_mean" if task == "earnings" else "historical_median"
    history = pq.read_table(train_path, columns=[TIME, ZONE, TARGET]).to_pandas() if task == "earnings" else training
    baseline = _historical_baseline(history, task, settings.minimum_history)
    del history
    models = {baseline_name: baseline}
    validation_mae = {baseline_name: float(np.abs(y_validation - predict(baseline, val_features)).mean())}
    parameters = {baseline_name: {"minimum_history": settings.minimum_history}}
    trials = []
    families = {
        "ridge": [
            ({"alpha": alpha}, _ridge(task, alpha)) for alpha in settings.ridge_alphas
        ],
        "hist_gradient_boosting": [
            ({"max_iter": iterations, "max_leaf_nodes": leaves}, _boosting(task, train_features, iterations, leaves))
            for iterations, leaves in settings.boosting_candidates
        ],
    }
    with threadpool_limits(limits=settings.threads):
        for family, candidates in families.items():
            for params, model in candidates:
                model.fit(train_features, y_train)
                mae = float(np.abs(y_validation - predict(model, val_features)).mean())
                trials.append({"family": family, **params, "validation_mae": mae})
                print_status(f"{task} {family} {params} validation MAE {mae:.5f}", flush=True)
                if family not in models or mae < validation_mae[family]:
                    models[family], validation_mae[family], parameters[family] = model, mae, params
        if task == "pickup_wait":
            params = parameters["hist_gradient_boosting"]
            no_zone = _boosting(task, train_features, params["max_iter"], params["max_leaf_nodes"], use_zone=False)
            models["boosting_without_zone"] = no_zone.fit(train_features, y_train)
            validation_mae["boosting_without_zone"] = float(
                np.abs(y_validation - predict(no_zone, val_features)).mean()
            )
            parameters["boosting_without_zone"] = {**params, "uses_zone": False}

    model_order = [baseline_name, "ridge", "hist_gradient_boosting"]
    selected = min(model_order, key=validation_mae.__getitem__)
    selection = {
        "task": task, "baseline": baseline_name, "selected": selected, "train_fit_rows": len(training),
        "validation_rows": len(validation), "validation_mae": validation_mae, "selected_parameters": parameters,
        "trials": trials, "fit_seed": settings.seed,
    }
    return models, selection
