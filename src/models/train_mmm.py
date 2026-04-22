"""Train the current MMM on the validated weekly-city dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import struct
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "data" / "processed" / "mmm_dataset_semanal_ciudad.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "modelo_mmm.md"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_PLOTS_DIR = DEFAULT_OUTPUT_DIR / "plots"

MODELED_CITIES = ["Barcelona", "Bilbao", "Madrid", "Sevilla", "Valencia"]
TARGET_COLUMN = "ventas_netas_sin_iva_eur"

TRAFFIC_FEATURES = [
    "trafico_visitas_tienda",
    "trafico_sesiones_web",
]

CALENDAR_FEATURES = [
    "cal_dias_observados",
    "cal_dias_payday",
    "cal_dias_rebajas",
    "cal_dias_black_friday",
    "cal_dias_navidad",
    "cal_dias_semana_santa",
    "cal_dias_vacaciones_escolares",
    "cal_dias_festivo_local",
    "cal_dias_incidencia_ecommerce",
    "cal_media_temperatura_media_c",
    "cal_media_lluvia_indice",
    "cal_media_turismo_indice",
]

DIGITAL_MEDIA_COLUMNS = {
    "inv_display_eur",
    "inv_email_crm_eur",
    "inv_paid_search_eur",
    "inv_social_paid_eur",
    "inv_video_online_eur",
}

OFFLINE_MEDIA_COLUMNS = {
    "inv_exterior_eur",
    "inv_prensa_eur",
    "inv_radio_local_eur",
}


@dataclass(frozen=True)
class MediaTransformConfig:
    variant_name: str = "current_log"
    lag_weeks: int = 0
    uniform_adstock: float = 0.0
    adstock_profile: str = "none"


def parse_float_list(value: str | None) -> list[float]:
    text = str(value or "").strip()
    if not text:
        return []
    return [safe_float(part.strip()) for part in text.split(",") if str(part).strip()]


def clamp_adstock(value: float) -> float:
    return max(0.0, min(0.95, safe_float(value)))


def adstock_profile_decays(profile: str, media_columns: list[str]) -> dict[str, float]:
    normalized_profile = str(profile or "none").strip().lower()
    if normalized_profile == "family_balanced":
        return {
            column: (
                0.15
                if column == "inv_email_crm_eur"
                else 0.20
                if column in {"inv_paid_search_eur", "inv_social_paid_eur"}
                else 0.28
                if column in {"inv_display_eur", "inv_video_online_eur"}
                else 0.48
                if column in OFFLINE_MEDIA_COLUMNS
                else 0.0
            )
            for column in media_columns
        }
    if normalized_profile == "family_recall":
        return {
            column: (
                0.12
                if column == "inv_email_crm_eur"
                else 0.18
                if column in {"inv_paid_search_eur", "inv_social_paid_eur"}
                else 0.32
                if column in {"inv_display_eur", "inv_video_online_eur"}
                else 0.55
                if column in OFFLINE_MEDIA_COLUMNS
                else 0.0
            )
            for column in media_columns
        }
    return {column: 0.0 for column in media_columns}


def resolve_channel_adstock(
    media_columns: list[str],
    config: MediaTransformConfig,
) -> dict[str, float]:
    if config.uniform_adstock > 0.0:
        decay = clamp_adstock(config.uniform_adstock)
        return {column: decay for column in media_columns}
    return {
        column: clamp_adstock(decay)
        for column, decay in adstock_profile_decays(config.adstock_profile, media_columns).items()
    }


def adstock_feature_name(media_column: str, lag_weeks: int, adstock_decay: float) -> str:
    decay_tag = f"{int(round(clamp_adstock(adstock_decay) * 100)):02d}"
    if lag_weeks <= 0 and adstock_decay <= 1e-12:
        return f"log_{media_column}"
    return f"log_media_lag{max(0, lag_weeks)}_ad{decay_tag}_{media_column}"


def shifted_series(values: list[float], lag_weeks: int) -> list[float]:
    if lag_weeks <= 0:
        return values[:]
    prefix = [0.0 for _ in range(lag_weeks)]
    return prefix + values[:-lag_weeks]


def geometric_adstock(values: list[float], decay: float) -> list[float]:
    carry = 0.0
    results = []
    for value in values:
        carry = max(0.0, value) + clamp_adstock(decay) * carry
        results.append(carry)
    return results


def apply_media_transforms(
    records: list[dict[str, Any]],
    media_columns: list[str],
    config: MediaTransformConfig,
) -> dict[str, str]:
    channel_decays = resolve_channel_adstock(media_columns, config)
    records_by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        records_by_city[str(record["ciudad"])].append(record)

    feature_map: dict[str, str] = {}
    for media_column in media_columns:
        decay = channel_decays.get(media_column, 0.0)
        feature_name = adstock_feature_name(media_column, config.lag_weeks, decay)
        feature_map[media_column] = feature_name
        for city_rows in records_by_city.values():
            raw_values = [safe_float(row.get(media_column, 0.0)) for row in city_rows]
            lagged_values = shifted_series(raw_values, config.lag_weeks)
            adstocked_values = geometric_adstock(lagged_values, decay)
            for row, transformed_value in zip(city_rows, adstocked_values):
                row[feature_name] = math.log1p(max(0.0, transformed_value))
    return feature_map


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except ValueError:
        return default


def parse_week(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d")


def slug(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def load_records(dataset_path: Path) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    with dataset_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        media_columns = [column for column in fieldnames if column.startswith("inv_")]
        records: list[dict[str, Any]] = []
        week_index: dict[str, int] = {}
        weeks = sorted({row["semana_inicio"] for row in csv.DictReader(dataset_path.open("r", encoding="utf-8", newline=""))})

    week_index = {week: index for index, week in enumerate(weeks)}
    with dataset_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["ciudad"] not in MODELED_CITIES:
                continue
            record: dict[str, Any] = {
                "semana_inicio": row["semana_inicio"],
                "ciudad": row["ciudad"],
                TARGET_COLUMN: safe_float(row[TARGET_COLUMN]),
            }
            for column in fieldnames:
                if column in {"semana_inicio", "semana_fin", "ciudad"}:
                    continue
                record[column] = safe_float(row.get(column, ""))

            week_number = safe_float(row.get("semana_iso"))
            record["week_sin"] = math.sin(2 * math.pi * week_number / 52.0)
            record["week_cos"] = math.cos(2 * math.pi * week_number / 52.0)
            record["trend_index"] = float(week_index[row["semana_inicio"]])
            for city in MODELED_CITIES[1:]:
                record[f"city_{slug(city)}"] = 1.0 if row["ciudad"] == city else 0.0
            records.append(record)

    records.sort(key=lambda item: (item["ciudad"], item["semana_inicio"]))
    return records, media_columns, fieldnames


def feature_value(record: dict[str, Any], feature_name: str) -> float:
    if feature_name in record:
        return safe_float(record.get(feature_name, 0.0))
    if feature_name.startswith("log_"):
        return math.log1p(max(0.0, safe_float(record.get(feature_name[4:], 0.0))))
    return safe_float(record.get(feature_name, 0.0))


def target_value(record: dict[str, Any], log_target: bool) -> float:
    y = safe_float(record[TARGET_COLUMN])
    return math.log1p(max(0.0, y)) if log_target else y


def split_records(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    weeks = sorted({record["semana_inicio"] for record in records})
    train_weeks = {week for index, week in enumerate(weeks) if index % 5 in {0, 1, 2}}
    val_weeks = {week for index, week in enumerate(weeks) if index % 5 == 3}
    test_weeks = {week for index, week in enumerate(weeks) if index % 5 == 4}
    return {
        "train": [record for record in records if record["semana_inicio"] in train_weeks],
        "val": [record for record in records if record["semana_inicio"] in val_weeks],
        "test": [record for record in records if record["semana_inicio"] in test_weeks],
        "train_val": [record for record in records if record["semana_inicio"] in train_weeks | val_weeks],
        "all": records,
    }


def build_matrix(records: list[dict[str, Any]], features: list[str]) -> list[list[float]]:
    return [[feature_value(record, feature) for feature in features] for record in records]


def vector_y(records: list[dict[str, Any]], log_target: bool) -> list[float]:
    return [target_value(record, log_target) for record in records]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if not values:
        return 1.0
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / len(values)
    return math.sqrt(variance) if variance > 1e-12 else 1.0


def actual_std(values: list[float]) -> float:
    if not values:
        return 0.0
    avg = mean(values)
    variance = sum((value - avg) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def standardize_fit(matrix: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    if not matrix:
        return [], [], []
    columns = len(matrix[0])
    means = [mean([row[index] for row in matrix]) for index in range(columns)]
    stds = [std([row[index] for row in matrix]) for index in range(columns)]
    return standardize_apply(matrix, means, stds), means, stds


def standardize_apply(matrix: list[list[float]], means: list[float], stds: list[float]) -> list[list[float]]:
    return [
        [(row[index] - means[index]) / stds[index] for index in range(len(means))]
        for row in matrix
    ]


def correlation(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or not x:
        return 0.0
    mx = mean(x)
    my = mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
    den_y = math.sqrt(sum((b - my) ** 2 for b in y))
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / (den_x * den_y)


def remove_multicollinearity(
    records: list[dict[str, Any]],
    features: list[str],
    y: list[float],
    threshold: float = 0.97,
) -> tuple[list[str], list[dict[str, Any]]]:
    matrix = build_matrix(records, features)
    kept = []
    dropped = []

    for idx, feature in enumerate(features):
        values = [row[idx] for row in matrix]
        if actual_std(values) <= 1e-9:
            dropped.append({"feature": feature, "reason": "zero_variance"})
            continue
        kept.append(feature)

    changed = True
    while changed:
        changed = False
        matrix = build_matrix(records, kept)
        for i in range(len(kept)):
            for j in range(i + 1, len(kept)):
                corr = abs(correlation([row[i] for row in matrix], [row[j] for row in matrix]))
                if corr > threshold:
                    corr_i = abs(correlation([row[i] for row in matrix], y))
                    corr_j = abs(correlation([row[j] for row in matrix], y))
                    drop_index = j if corr_i >= corr_j else i
                    dropped.append(
                        {
                            "feature": kept[drop_index],
                            "reason": f"high_correlation_{corr:.4f}_with_{kept[i if drop_index == j else j]}",
                        }
                    )
                    kept.pop(drop_index)
                    changed = True
                    break
            if changed:
                break

    return kept, dropped


def solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    aug = [row[:] + [b_value] for row, b_value in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-10:
            raise ValueError("Singular matrix in OLS fit.")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        for item in range(col, n + 1):
            aug[col][item] /= pivot_value
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            for item in range(col, n + 1):
                aug[row][item] -= factor * aug[col][item]
    return [aug[row][n] for row in range(n)]


@dataclass
class LinearModel:
    name: str
    feature_names: list[str]
    intercept: float
    coefficients: list[float]
    means: list[float]
    stds: list[float]
    log_target: bool
    alpha: float | None = None
    l1_ratio: float | None = None

    def predict_target_space(self, records: list[dict[str, Any]]) -> list[float]:
        preds = []
        for record in records:
            value = self.intercept
            for index, feature in enumerate(self.feature_names):
                x = (feature_value(record, feature) - self.means[index]) / self.stds[index]
                value += self.coefficients[index] * x
            preds.append(value)
        return preds

    def predict_sales(self, records: list[dict[str, Any]]) -> list[float]:
        preds = self.predict_target_space(records)
        if self.log_target:
            return [max(0.0, math.exp(value) - 1.0) for value in preds]
        return preds

    def predict_sales_with_override(
        self,
        records: list[dict[str, Any]],
        override_feature: str,
        override_value: float,
    ) -> list[float]:
        preds = []
        override_index = self.feature_names.index(override_feature)
        for record in records:
            value = self.intercept
            for index, feature in enumerate(self.feature_names):
                raw_x = override_value if index == override_index else feature_value(record, feature)
                x = (raw_x - self.means[index]) / self.stds[index]
                value += self.coefficients[index] * x
            preds.append(max(0.0, math.exp(value) - 1.0) if self.log_target else value)
        return preds

    def predict_sales_with_overrides(
        self,
        records: list[dict[str, Any]],
        overrides: dict[str, float],
    ) -> list[float]:
        override_indices = {
            self.feature_names.index(feature): value
            for feature, value in overrides.items()
            if feature in self.feature_names
        }
        preds = []
        for record in records:
            value = self.intercept
            for index, feature in enumerate(self.feature_names):
                raw_x = override_indices.get(index, feature_value(record, feature))
                x = (raw_x - self.means[index]) / self.stds[index]
                value += self.coefficients[index] * x
            preds.append(max(0.0, math.exp(value) - 1.0) if self.log_target else value)
        return preds


def fit_ols(name: str, records: list[dict[str, Any]], features: list[str], log_target: bool) -> LinearModel:
    x_raw = build_matrix(records, features)
    y = vector_y(records, log_target)
    x, means, stds = standardize_fit(x_raw)
    design = [[1.0] + row for row in x]
    p = len(design[0])
    xtx = [[0.0 for _ in range(p)] for _ in range(p)]
    xty = [0.0 for _ in range(p)]
    for row, target in zip(design, y):
        for i in range(p):
            xty[i] += row[i] * target
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    beta = solve_linear_system(xtx, xty)
    return LinearModel(
        name=name,
        feature_names=features,
        intercept=beta[0],
        coefficients=beta[1:],
        means=means,
        stds=stds,
        log_target=log_target,
    )


def soft_threshold(value: float, threshold: float) -> float:
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return 0.0


def fit_elastic_net(
    name: str,
    records: list[dict[str, Any]],
    features: list[str],
    alpha: float,
    l1_ratio: float,
    positive_features: set[str],
    max_iter: int = 5000,
    tolerance: float = 1e-7,
) -> LinearModel:
    x_raw = build_matrix(records, features)
    y = vector_y(records, log_target=True)
    x, means, stds = standardize_fit(x_raw)
    y_mean = mean(y)
    y_centered = [value - y_mean for value in y]
    n = len(records)
    p = len(features)
    beta = [0.0 for _ in range(p)]
    positive_indices = {index for index, feature in enumerate(features) if feature in positive_features}
    residual = y_centered[:]

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(p):
            old_beta = beta[j]
            for i in range(n):
                residual[i] += x[i][j] * old_beta
            rho = sum(x[i][j] * residual[i] for i in range(n)) / n
            new_beta = soft_threshold(rho, alpha * l1_ratio) / (1.0 + alpha * (1.0 - l1_ratio))
            if j in positive_indices and new_beta < 0:
                new_beta = 0.0
            beta[j] = new_beta
            for i in range(n):
                residual[i] -= x[i][j] * new_beta
            max_delta = max(max_delta, abs(new_beta - old_beta))
        if max_delta < tolerance:
            break

    return LinearModel(
        name=name,
        feature_names=features,
        intercept=y_mean,
        coefficients=beta,
        means=means,
        stds=stds,
        log_target=True,
        alpha=alpha,
        l1_ratio=l1_ratio,
    )


def metrics(actual: list[float], predicted: list[float]) -> dict[str, float]:
    if not actual:
        return {"r2": 0.0, "rmse": 0.0, "mae": 0.0}
    y_mean = mean(actual)
    ss_tot = sum((value - y_mean) ** 2 for value in actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    rmse = math.sqrt(ss_res / len(actual))
    mae = sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)
    return {"r2": r2, "rmse": rmse, "mae": mae}


def evaluate_model(model: LinearModel, splits: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    result = {}
    for split_name in ["train", "val", "test", "all"]:
        records = splits[split_name]
        actual = [safe_float(record[TARGET_COLUMN]) for record in records]
        predicted = model.predict_sales(records)
        result[split_name] = metrics(actual, predicted)
    return result


def coefficient_table(model: LinearModel, media_feature_map: dict[str, str] | None = None) -> list[dict[str, Any]]:
    feature_to_channel = {
        feature_name: channel
        for channel, feature_name in (media_feature_map or {}).items()
    }
    rows = []
    for feature, coef, std_value in zip(model.feature_names, model.coefficients, model.stds):
        raw_coef = coef / std_value if std_value else 0.0
        rows.append(
            {
                "feature": feature,
                "source_channel": feature_to_channel.get(feature, ""),
                "coef_standardized": coef,
                "coef_raw_feature_scale": raw_coef,
            }
        )
    return sorted(rows, key=lambda item: abs(item["coef_standardized"]), reverse=True)


def tune_elastic_net(
    splits: dict[str, list[dict[str, Any]]],
    features: list[str],
    positive_features: set[str],
    alpha_grid: list[float] | None = None,
    l1_ratio_grid: list[float] | None = None,
) -> tuple[LinearModel, dict[str, Any]]:
    alphas = alpha_grid or [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
    l1_ratios = l1_ratio_grid or [0.0, 0.2, 0.5, 0.8]
    candidates = []

    for alpha in alphas:
        for l1_ratio in l1_ratios:
            model = fit_elastic_net(
                "Elastic Net log-log",
                splits["train"],
                features,
                alpha=alpha,
                l1_ratio=l1_ratio,
                positive_features=positive_features,
            )
            evals = evaluate_model(model, splits)
            gap = evals["train"]["r2"] - evals["val"]["r2"]
            nonzero_media = sum(
                1
                for feature, coef in zip(model.feature_names, model.coefficients)
                if feature in positive_features and coef > 1e-8
            )
            candidates.append(
                {
                    "alpha": alpha,
                    "l1_ratio": l1_ratio,
                    "val_r2": evals["val"]["r2"],
                    "train_r2": evals["train"]["r2"],
                    "gap": gap,
                    "nonzero_media": nonzero_media,
                    "model": model,
                    "metrics": evals,
                }
            )

    best_val = max(item["val_r2"] for item in candidates)
    viable = [
        item
        for item in candidates
        if item["nonzero_media"] >= 2 and item["val_r2"] >= best_val - 0.03
    ]
    if not viable:
        viable = candidates
    viable.sort(
        key=lambda item: (
            item["val_r2"] - max(0.0, item["gap"] - 0.12),
            item["nonzero_media"],
            -item["gap"],
        ),
        reverse=True,
    )
    best = viable[0]
    final_model = fit_elastic_net(
        "Elastic Net log-log",
        splits["train_val"],
        features,
        alpha=best["alpha"],
        l1_ratio=best["l1_ratio"],
        positive_features=positive_features,
    )
    return final_model, {
        "best_alpha": best["alpha"],
        "best_l1_ratio": best["l1_ratio"],
        "validation_r2_during_tuning": best["val_r2"],
        "train_r2_during_tuning": best["train_r2"],
        "nonzero_media_during_tuning": best["nonzero_media"],
        "candidate_count": len(candidates),
        "alpha_grid": alphas,
        "l1_ratio_grid": l1_ratios,
    }


def channel_contributions(
    model: LinearModel,
    records: list[dict[str, Any]],
    media_feature_map: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    full_pred = model.predict_sales(records)
    contributions = []
    weekly_evolution: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    media_features = [
        feature_name
        for feature_name in media_feature_map.values()
        if feature_name in model.feature_names
    ]
    no_media_pred = model.predict_sales_with_overrides(records, {feature: 0.0 for feature in media_features})
    combined_media_contribution = sum(max(0.0, full - base) for full, base in zip(full_pred, no_media_pred))
    raw_increments: dict[str, float] = {}
    raw_weekly: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for media_column, feature in media_feature_map.items():
        if feature not in model.feature_names:
            continue
        without_channel = model.predict_sales_with_override(records, feature, 0.0)
        channel_contribution = sum(max(0.0, full - base) for full, base in zip(full_pred, without_channel))
        raw_increments[media_column] = channel_contribution
        for record, full, base in zip(records, full_pred, without_channel):
            raw_weekly[record["semana_inicio"]][media_column] += max(0.0, full - base)

    raw_total = sum(raw_increments.values())
    for media_column, feature in media_feature_map.items():
        if feature not in model.feature_names:
            continue
        normalized_contribution = (
            raw_increments.get(media_column, 0.0) / raw_total * combined_media_contribution
            if raw_total
            else 0.0
        )
        for week, values in raw_weekly.items():
            week_raw_total = sum(values.values())
            week_no_media = 0.0
            week_full = 0.0
            for record, full, base in zip(records, full_pred, no_media_pred):
                if record["semana_inicio"] == week:
                    week_full += full
                    week_no_media += base
            week_combined = max(0.0, week_full - week_no_media)
            weekly_evolution[week][media_column] = (
                values.get(media_column, 0.0) / week_raw_total * week_combined
                if week_raw_total
                else 0.0
            )
        contributions.append(
            {
                "channel": media_column,
                "contribution_eur": normalized_contribution,
                "coefficient": model.coefficients[model.feature_names.index(feature)],
            }
        )

    total = sum(item["contribution_eur"] for item in contributions)
    for item in contributions:
        item["contribution_pct"] = item["contribution_eur"] / total * 100 if total else 0.0
    contributions.sort(key=lambda item: item["contribution_eur"], reverse=True)
    return contributions, weekly_evolution


def baseline_diagnostics(
    model: LinearModel,
    records: list[dict[str, Any]],
    media_feature_map: dict[str, str],
) -> dict[str, Any]:
    media_features = [
        feature_name
        for feature_name in media_feature_map.values()
        if feature_name in model.feature_names
    ]
    if not media_features:
        return {
            "total_predicted_eur": 0.0,
            "neutral_baseline_share_pct": 0.0,
            "neutral_incremental_share_pct": 0.0,
            "zero_media_base_share_pct": 0.0,
            "zero_media_incremental_share_pct": 0.0,
            "neutral_negative_observations": 0,
            "zero_media_negative_observations": 0,
        }

    full_pred = model.predict_sales(records)
    total_predicted = sum(full_pred)
    neutral_overrides = {
        feature_name: model.means[model.feature_names.index(feature_name)]
        for feature_name in media_features
    }
    neutral_pred = model.predict_sales_with_overrides(records, neutral_overrides)
    zero_pred = model.predict_sales_with_overrides(records, {feature_name: 0.0 for feature_name in media_features})
    neutral_incremental = [full - base for full, base in zip(full_pred, neutral_pred)]
    zero_incremental = [full - base for full, base in zip(full_pred, zero_pred)]
    neutral_total = sum(neutral_pred)
    zero_total = sum(zero_pred)
    neutral_incremental_total = sum(neutral_incremental)
    zero_incremental_total = sum(zero_incremental)
    return {
        "total_predicted_eur": total_predicted,
        "neutral_baseline_eur": neutral_total,
        "neutral_incremental_eur": neutral_incremental_total,
        "neutral_baseline_share_pct": neutral_total / total_predicted * 100 if total_predicted else 0.0,
        "neutral_incremental_share_pct": neutral_incremental_total / total_predicted * 100 if total_predicted else 0.0,
        "zero_media_base_eur": zero_total,
        "zero_media_incremental_eur": zero_incremental_total,
        "zero_media_base_share_pct": zero_total / total_predicted * 100 if total_predicted else 0.0,
        "zero_media_incremental_share_pct": zero_incremental_total / total_predicted * 100 if total_predicted else 0.0,
        "neutral_negative_observations": sum(1 for value in neutral_incremental if value < 0.0),
        "zero_media_negative_observations": sum(1 for value in zero_incremental if value < 0.0),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "%": ["10001", "00010", "00100", "01000", "10001", "00000", "00000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
}


class Canvas:
    def __init__(self, width: int, height: int, color: tuple[int, int, int] = (255, 255, 255)):
        self.width = width
        self.height = height
        self.pixels = bytearray(color * (width * height))

    def set_pixel(self, x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            self.pixels[idx : idx + 3] = bytes(color)

    def rect(self, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        for y in range(max(0, y0), min(self.height, y1)):
            for x in range(max(0, x0), min(self.width, x1)):
                self.set_pixel(x, y, color)

    def line(self, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], width: int = 1) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            for wx in range(-width // 2, width // 2 + 1):
                for wy in range(-width // 2, width // 2 + 1):
                    self.set_pixel(x0 + wx, y0 + wy, color)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    def text(self, x: int, y: int, text: str, color: tuple[int, int, int], scale: int = 2) -> None:
        cursor = x
        for char in text.upper():
            pattern = FONT.get(char, FONT[" "])
            for row_idx, row in enumerate(pattern):
                for col_idx, bit in enumerate(row):
                    if bit == "1":
                        self.rect(
                            cursor + col_idx * scale,
                            y + row_idx * scale,
                            cursor + (col_idx + 1) * scale,
                            y + (row_idx + 1) * scale,
                            color,
                        )
            cursor += 6 * scale

    def save_png(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = b"".join(
            b"\x00" + bytes(self.pixels[y * self.width * 3 : (y + 1) * self.width * 3])
            for y in range(self.height)
        )

        def chunk(kind: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + kind
                + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b"")
        )
        path.write_bytes(png)


def scaled_points(values: list[float], x0: int, y0: int, x1: int, y1: int, vmin: float, vmax: float) -> list[tuple[int, int]]:
    if len(values) == 1:
        return [(x0, (y0 + y1) // 2)]
    points = []
    span = vmax - vmin if vmax > vmin else 1.0
    for index, value in enumerate(values):
        x = x0 + int(index / (len(values) - 1) * (x1 - x0))
        y = y1 - int((value - vmin) / span * (y1 - y0))
        points.append((x, y))
    return points


def plot_actual_pred(path: Path, weekly_actual: list[float], weekly_pred: list[float]) -> None:
    canvas = Canvas(1100, 650)
    x0, y0, x1, y1 = 80, 80, 1040, 560
    canvas.text(80, 30, "REAL VS PREDICHO", (20, 20, 20), 2)
    canvas.line(x0, y1, x1, y1, (60, 60, 60), 2)
    canvas.line(x0, y0, x0, y1, (60, 60, 60), 2)
    vmax = max(max(weekly_actual), max(weekly_pred))
    vmin = min(min(weekly_actual), min(weekly_pred))
    for values, color in [(weekly_actual, (30, 100, 190)), (weekly_pred, (210, 80, 50))]:
        points = scaled_points(values, x0, y0, x1, y1, vmin, vmax)
        for p0, p1 in zip(points, points[1:]):
            canvas.line(p0[0], p0[1], p1[0], p1[1], color, 2)
    canvas.text(760, 30, "AZUL REAL  ROJO PRED", (30, 30, 30), 2)
    canvas.save_png(path)


def plot_bar(path: Path, contributions: list[dict[str, Any]]) -> None:
    canvas = Canvas(1000, 650)
    canvas.text(70, 30, "CONTRIBUCION POR CANAL", (20, 20, 20), 2)
    x0, y0, x1, y1 = 260, 90, 940, 570
    max_value = max([item["contribution_eur"] for item in contributions] or [1.0])
    if max_value <= 0:
        max_value = 1.0
    colors = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127)]
    bar_h = max(24, int((y1 - y0) / max(1, len(contributions)) * 0.55))
    for idx, item in enumerate(contributions):
        y = y0 + idx * int((y1 - y0) / max(1, len(contributions)))
        width = int(item["contribution_eur"] / max_value * (x1 - x0))
        label = item["channel"].replace("inv_", "").replace("_eur", "")[:24]
        canvas.text(20, y + 4, label, (20, 20, 20), 1)
        canvas.rect(x0, y, x0 + width, y + bar_h, colors[idx % len(colors)])
        canvas.text(x0 + width + 10, y + 4, f"{item['contribution_pct']:.1f}%", (20, 20, 20), 1)
    canvas.save_png(path)


def plot_top2_evolution(path: Path, weeks: list[str], series: dict[str, list[float]]) -> None:
    canvas = Canvas(1100, 650)
    x0, y0, x1, y1 = 80, 80, 1040, 560
    canvas.text(80, 30, "EVOLUCION TOP 2 CANALES", (20, 20, 20), 2)
    canvas.line(x0, y1, x1, y1, (60, 60, 60), 2)
    canvas.line(x0, y0, x0, y1, (60, 60, 60), 2)
    all_values = [value for values in series.values() for value in values]
    vmax = max(all_values or [1.0])
    vmin = min(all_values or [0.0])
    colors = [(30, 100, 190), (210, 80, 50)]
    for idx, (name, values) in enumerate(series.items()):
        points = scaled_points(values, x0, y0, x1, y1, vmin, vmax)
        for p0, p1 in zip(points, points[1:]):
            canvas.line(p0[0], p0[1], p1[0], p1[1], colors[idx], 2)
        canvas.text(760, 30 + idx * 24, name.replace("inv_", "").replace("_eur", "")[:24], colors[idx], 2)
    canvas.save_png(path)


def generate_plots(
    plots_dir: Path,
    records: list[dict[str, Any]],
    model: LinearModel,
    contributions: list[dict[str, Any]],
    weekly_evolution: dict[str, dict[str, float]],
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    preds = model.predict_sales(records)
    weekly_actual = defaultdict(float)
    weekly_pred = defaultdict(float)
    for record, pred in zip(records, preds):
        weekly_actual[record["semana_inicio"]] += safe_float(record[TARGET_COLUMN])
        weekly_pred[record["semana_inicio"]] += pred
    weeks = sorted(weekly_actual)
    plot_actual_pred(
        plots_dir / "real_vs_predicho.png",
        [weekly_actual[week] for week in weeks],
        [weekly_pred[week] for week in weeks],
    )
    plot_bar(plots_dir / "contribucion_canales.png", contributions)
    top2 = [item["channel"] for item in contributions[:2]]
    series = {channel: [weekly_evolution[week].get(channel, 0.0) for week in weeks] for channel in top2}
    plot_top2_evolution(plots_dir / "evolucion_top2_canales.png", weeks, series)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_Sin registros._"
    output = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        output.append("| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |")
    return "\n".join(output)


def write_report(
    path: Path,
    results: dict[str, Any],
    contributions: list[dict[str, Any]],
    selected_features: dict[str, list[str]],
    dropped_features: list[dict[str, Any]],
) -> None:
    final_metrics = results["iterations"]["iteration_3_elastic_net"]["metrics"]
    transform_info = results.get("media_transform", {})
    uses_adstock = safe_float(transform_info.get("uniform_adstock")) > 0.0 or str(transform_info.get("adstock_profile", "none")) != "none"
    transform_description = (
        "columnas `inv_*` transformadas como `log(inversion + 1)` en el modelo final."
        if not uses_adstock
        else (
            "columnas `inv_*` transformadas como "
            f"`log(1 + adstock_geometrico)` con lag={int(safe_float(transform_info.get('lag_weeks', 0)))} "
            f"y perfil `{transform_info.get('adstock_profile', 'custom')}`."
        )
    )
    lines = [
        "# Modelo MMM - Fase 3",
        "",
        "## Alcance",
        "",
        "Modelo construido sobre `data/processed/mmm_dataset_semanal_ciudad.csv`, filtrando solo las ciudades con ventas reales: Barcelona, Bilbao, Madrid, Sevilla y Valencia.",
        "",
        "No se modifica el dataset original, no se construye Streamlit y no se prepara presentación.",
        "",
        "## Preparación",
        "",
        f"Variable objetivo: `{TARGET_COLUMN}`.",
        "",
        f"Filas usadas tras filtrar semanas completas: {results['n_rows']}. Filas excluidas por semanas parciales de borde: {results['excluded_incomplete_week_rows']}.",
        "",
        f"Variables de medios: {transform_description}",
        "",
        "Variables de tráfico usadas: visitas tienda y sesiones web. Se excluyen pedidos y tasas de conversión para reducir fuga de información hacia ventas.",
        "",
        "Variables de calendario usadas: días/flags semanales, clima, turismo y estacionalidad semanal.",
        "",
        f"Estrategia de validación: {results['split_strategy']}, con semanas intercaladas para evaluar capacidad explicativa sin convertir el MMM en un forecast puro del último tramo.",
        "",
        "## Iteraciones",
        "",
        markdown_table(
            ["modelo", "train R2", "val R2", "test R2", "test RMSE", "test MAE"],
            [
                [
                    name,
                    round(values["metrics"]["train"]["r2"], 4),
                    round(values["metrics"]["val"]["r2"], 4),
                    round(values["metrics"]["test"]["r2"], 4),
                    round(values["metrics"]["test"]["rmse"], 2),
                    round(values["metrics"]["test"]["mae"], 2),
                ]
                for name, values in results["iterations"].items()
            ],
        ),
        "",
        "## Modelo final",
        "",
        (
            "Modelo elegido: Ridge log-log "
            if results["best_hyperparameters"]["best_l1_ratio"] == 0.0
            else "Modelo elegido: Elastic Net log-log "
        )
        + f"con alpha={results['best_hyperparameters']['best_alpha']} y l1_ratio={results['best_hyperparameters']['best_l1_ratio']}.",
        "",
        f"R2 test final: **{final_metrics['test']['r2']:.4f}**.",
        "",
        f"RMSE test: **{final_metrics['test']['rmse']:.2f}**.",
        "",
        f"MAE test: **{final_metrics['test']['mae']:.2f}**.",
        "",
        "Los coeficientes de medios se restringen a no negativos para evitar señales de negocio absurdas en canales pagados.",
        "",
        "## Contribución de canales",
        "",
        markdown_table(
            ["canal", "contribución absoluta", "contribución %", "coeficiente"],
            [
                [
                    item["channel"],
                    round(item["contribution_eur"], 2),
                    round(item["contribution_pct"], 2),
                    round(item["coefficient"], 6),
                ]
                for item in contributions
            ],
        ),
        "",
        "## Variables descartadas por multicolinealidad",
        "",
        markdown_table(
            ["variable", "motivo"],
            [[item["feature"], item["reason"]] for item in dropped_features],
        ),
        "",
        "## Interpretación",
        "",
        "El modelo final prioriza estabilidad e interpretación sobre R2 perfecto. La lectura correcta es direccional: qué canales explican más variación atribuible dentro de un panel semanal-ciudad, no causalidad experimental pura.",
        "",
        "## Limitaciones",
        "",
        (
            "- No hay adstock ni saturación todavía."
            if not uses_adstock
            else "- El adstock aplicado sigue siendo una aproximación geométrica simple, no una calibración causal definitiva."
        ),
        "- Solo se modelan las 5 ciudades con ventas reales.",
        "- Las contribuciones dependen de la especificación log-log regularizada.",
        (
            "- La siguiente mejora natural es incorporar saturación y validación temporal más estricta."
            if uses_adstock
            else "- La siguiente mejora natural es incorporar adstock, saturación y validación temporal más estricta."
        ),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def train_mmm(
    dataset_path: Path = DEFAULT_DATASET,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Path = DEFAULT_REPORT,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
    media_transform_config: MediaTransformConfig | None = None,
    alpha_grid: list[float] | None = None,
    l1_ratio_grid: list[float] | None = None,
) -> dict[str, Any]:
    transform_config = media_transform_config or MediaTransformConfig()
    records, media_columns, _ = load_records(dataset_path)
    if not records:
        raise ValueError("No modeling records found after city filter.")
    rows_after_city_filter = len(records)
    records = [record for record in records if safe_float(record.get("cal_dias_observados", 7.0)) >= 7.0]
    excluded_incomplete_weeks_rows = rows_after_city_filter - len(records)
    if not records:
        raise ValueError("No complete-week records found after filtering.")
    media_feature_map = apply_media_transforms(records, media_columns, transform_config)
    splits = split_records(records)

    city_features = [f"city_{slug(city)}" for city in MODELED_CITIES[1:]]
    time_features = ["week_sin", "week_cos"]
    traffic_features = [feature for feature in TRAFFIC_FEATURES if feature in records[0]]
    calendar_features = [feature for feature in CALENDAR_FEATURES if feature in records[0]]

    iteration1_features = media_columns + city_features
    iteration1_features, dropped_i1 = remove_multicollinearity(
        splits["train"], iteration1_features, vector_y(splits["train"], log_target=False)
    )
    model1 = fit_ols("OLS media + ciudad", splits["train"], iteration1_features, log_target=False)

    iteration2_candidates = media_columns + traffic_features + calendar_features + city_features + time_features
    iteration2_features, dropped_i2 = remove_multicollinearity(
        splits["train"], iteration2_candidates, vector_y(splits["train"], log_target=False)
    )
    model2 = fit_ols("OLS media + trafico + calendario", splits["train"], iteration2_features, log_target=False)

    log_media_features = [media_feature_map[column] for column in media_columns]
    iteration3_candidates = log_media_features + traffic_features + calendar_features + city_features + time_features
    iteration3_features, dropped_i3 = remove_multicollinearity(
        splits["train"], iteration3_candidates, vector_y(splits["train"], log_target=True)
    )
    positive_features = set(log_media_features).intersection(iteration3_features)
    model3, best_hyperparameters = tune_elastic_net(
        splits,
        iteration3_features,
        positive_features,
        alpha_grid=alpha_grid,
        l1_ratio_grid=l1_ratio_grid,
    )
    model3.name = "Elastic Net log-log"

    iterations = {
        "iteration_1_ols_base": {
            "model": model1.name,
            "features": iteration1_features,
            "metrics": evaluate_model(model1, splits),
        },
        "iteration_2_ols_controls": {
            "model": model2.name,
            "features": iteration2_features,
            "metrics": evaluate_model(model2, splits),
        },
        "iteration_3_elastic_net": {
            "model": model3.name,
            "features": iteration3_features,
            "metrics": evaluate_model(model3, splits),
        },
    }

    contributions, weekly_evolution = channel_contributions(model3, splits["all"], media_feature_map)
    baseline_summary = baseline_diagnostics(model3, splits["all"], media_feature_map)
    generate_plots(plots_dir, splits["all"], model3, contributions, weekly_evolution)

    predictions = []
    pred_values = model3.predict_sales(splits["all"])
    for record, pred in zip(splits["all"], pred_values):
        predictions.append(
            {
                "semana_inicio": record["semana_inicio"],
                "ciudad": record["ciudad"],
                "ventas_reales": round(safe_float(record[TARGET_COLUMN]), 6),
                "ventas_predichas": round(pred, 6),
                "residuo": round(safe_float(record[TARGET_COLUMN]) - pred, 6),
            }
        )
    write_csv(
        output_dir / "model_predictions.csv",
        predictions,
        ["semana_inicio", "ciudad", "ventas_reales", "ventas_predichas", "residuo"],
    )
    coef_rows = coefficient_table(model3, media_feature_map=media_feature_map)
    write_csv(
        output_dir / "model_coefficients.csv",
        coef_rows,
        ["feature", "source_channel", "coef_standardized", "coef_raw_feature_scale"],
    )
    write_csv(
        output_dir / "channel_contributions.csv",
        contributions,
        ["channel", "contribution_eur", "contribution_pct", "coefficient"],
    )

    results = {
        "dataset": str(dataset_path.resolve()),
        "modeled_cities": MODELED_CITIES,
        "target": TARGET_COLUMN,
        "n_rows": len(records),
        "rows_after_city_filter_before_complete_week_filter": rows_after_city_filter,
        "excluded_incomplete_week_rows": excluded_incomplete_weeks_rows,
        "n_train": len(splits["train"]),
        "n_val": len(splits["val"]),
        "n_test": len(splits["test"]),
        "split_strategy": "blocked_interleaved_weeks_60_20_20",
        "variant_name": transform_config.variant_name,
        "media_columns": media_columns,
        "media_feature_map": media_feature_map,
        "media_transform": {
            "variant_name": transform_config.variant_name,
            "lag_weeks": transform_config.lag_weeks,
            "uniform_adstock": transform_config.uniform_adstock,
            "adstock_profile": transform_config.adstock_profile,
            "channel_adstock": resolve_channel_adstock(media_columns, transform_config),
        },
        "selected_features": {
            "iteration_1": iteration1_features,
            "iteration_2": iteration2_features,
            "iteration_3": iteration3_features,
        },
        "dropped_features": dropped_i1 + dropped_i2 + dropped_i3,
        "best_model": "iteration_3_elastic_net",
        "best_hyperparameters": best_hyperparameters,
        "iterations": iterations,
        "baseline_diagnostics": baseline_summary,
        "final_coefficients": coef_rows,
        "channel_contributions": contributions,
        "top_channels": contributions[:3],
        "plots": {
            "real_vs_predicho": str((plots_dir / "real_vs_predicho.png").resolve()),
            "contribucion_canales": str((plots_dir / "contribucion_canales.png").resolve()),
            "evolucion_top2_canales": str((plots_dir / "evolucion_top2_canales.png").resolve()),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(report_path, results, contributions, results["selected_features"], results["dropped_features"])
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train K-MODA MMM models.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--variant-name", type=str, default="current_log")
    parser.add_argument("--lag-weeks", type=int, default=0)
    parser.add_argument("--uniform-adstock", type=float, default=0.0)
    parser.add_argument(
        "--adstock-profile",
        type=str,
        default="none",
        choices=["none", "family_balanced", "family_recall"],
    )
    parser.add_argument("--alpha-grid", type=str, default="")
    parser.add_argument("--l1-grid", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = train_mmm(
        args.dataset,
        args.output_dir,
        args.report,
        args.plots_dir,
        media_transform_config=MediaTransformConfig(
            variant_name=args.variant_name,
            lag_weeks=max(0, args.lag_weeks),
            uniform_adstock=clamp_adstock(args.uniform_adstock),
            adstock_profile=args.adstock_profile,
        ),
        alpha_grid=parse_float_list(args.alpha_grid) or None,
        l1_ratio_grid=parse_float_list(args.l1_grid) or None,
    )
    final_metrics = results["iterations"]["iteration_3_elastic_net"]["metrics"]["test"]
    print("Modelo MMM entrenado correctamente.")
    print(f"Variante: {results.get('variant_name', 'current_log')}")
    print(f"R2 test final: {final_metrics['r2']:.4f}")
    print(f"RMSE test: {final_metrics['rmse']:.2f}")
    print(f"MAE test: {final_metrics['mae']:.2f}")
    print(
        "Baseline neutral / incremental:"
        f" {results['baseline_diagnostics']['neutral_baseline_share_pct']:.2f}% /"
        f" {results['baseline_diagnostics']['neutral_incremental_share_pct']:.2f}%"
    )
    print(f"Resultados: {args.output_dir / 'model_results.json'}")
    print(f"Reporte: {args.report}")


if __name__ == "__main__":
    main()
