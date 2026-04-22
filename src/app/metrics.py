"""Executive business metrics derived from validated MMM outputs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import cos, exp, log1p, pi, sin, sqrt
from statistics import median
from typing import Any


TARGET_COLUMN = "ventas_netas_sin_iva_eur"
DEFAULT_MARGIN_RATE = 0.40
BASELINE_BUSINESS_SHARE = 0.60


def safe_float(value: Any) -> float:
    try:
        if value is None or str(value).strip() == "":
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def std(values: list[float]) -> float:
    if not values:
        return 1.0
    avg = average(values)
    variance = sum((value - avg) ** 2 for value in values) / len(values)
    return sqrt(variance) if variance > 1e-12 else 1.0


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def slug(value: str) -> str:
    return str(value).lower().replace(" ", "_").replace("-", "_")


def pearson_correlation(x_values: list[float], y_values: list[float]) -> float:
    if len(x_values) != len(y_values) or not x_values:
        return 0.0

    mean_x = average(x_values)
    mean_y = average(y_values)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(x_values, y_values))
    denominator_x = sum((x - mean_x) ** 2 for x in x_values) ** 0.5
    denominator_y = sum((y - mean_y) ** 2 for y in y_values) ** 0.5
    if denominator_x == 0 or denominator_y == 0:
        return 0.0
    return numerator / (denominator_x * denominator_y)


def current_model_key(model_results: dict[str, Any]) -> str:
    best_model = str(model_results.get("best_model", "")).strip()
    iterations = model_results.get("iterations", {})
    if best_model and best_model in iterations:
        return best_model
    return next(reversed(iterations), "")


def current_model_features(model_results: dict[str, Any]) -> list[str]:
    model_key = current_model_key(model_results)
    iterations = model_results.get("iterations", {})
    if model_key in iterations:
        return [str(feature) for feature in iterations[model_key].get("features", [])]
    selected_features = model_results.get("selected_features", {})
    return [str(feature) for feature in selected_features.get("iteration_3", [])]


def current_media_feature_map(model_results: dict[str, Any]) -> dict[str, str]:
    media_feature_map = model_results.get("media_feature_map", {})
    if media_feature_map:
        return {
            str(channel): str(feature_name)
            for channel, feature_name in media_feature_map.items()
        }
    return {
        feature_name[4:]: feature_name
        for feature_name in current_model_features(model_results)
        if str(feature_name).startswith("log_inv_")
    }


def clamp_adstock(value: float) -> float:
    return max(0.0, min(0.95, safe_float(value)))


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
    rows: list[dict[str, Any]],
    model_results: dict[str, Any],
) -> None:
    media_feature_map = current_media_feature_map(model_results)
    if not rows or not media_feature_map:
        return

    transform_info = model_results.get("media_transform", {})
    lag_weeks = int(safe_float(transform_info.get("lag_weeks", 0)))
    uniform_adstock = clamp_adstock(transform_info.get("uniform_adstock", 0.0))
    channel_adstock = {
        str(channel): clamp_adstock(decay)
        for channel, decay in dict(transform_info.get("channel_adstock", {})).items()
    }

    rows_by_city: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_city[str(row.get("ciudad", ""))].append(row)

    for channel, feature_name in media_feature_map.items():
        decay = channel_adstock.get(channel, uniform_adstock)
        for city_rows in rows_by_city.values():
            raw_values = [safe_float(row.get(channel, 0.0)) for row in city_rows]
            lagged_values = shifted_series(raw_values, lag_weeks)
            adstocked_values = geometric_adstock(lagged_values, decay)
            for row, transformed_value in zip(city_rows, adstocked_values):
                row[feature_name] = log1p(max(0.0, transformed_value))


def week_sine(week_iso: Any) -> float:
    return sin(2 * pi * safe_float(week_iso) / 52.0)


def week_cosine(week_iso: Any) -> float:
    return cos(2 * pi * safe_float(week_iso) / 52.0)


def model_feature_value(row: dict[str, Any], feature_name: str) -> float:
    if feature_name in row:
        return safe_float(row.get(feature_name, 0.0))
    if feature_name.startswith("log_"):
        return log1p(max(0.0, safe_float(row.get(feature_name[4:], 0.0))))
    if feature_name.startswith("city_"):
        return 1.0 if slug(str(row.get("ciudad", ""))) == feature_name[5:] else 0.0
    if feature_name == "week_sin":
        return week_sine(row.get("semana_iso"))
    if feature_name == "week_cos":
        return week_cosine(row.get("semana_iso"))
    return safe_float(row.get(feature_name, 0.0))


def split_scope_rows(scoped_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    weeks = sorted({str(row["semana_inicio"]) for row in scoped_rows})
    train_weeks = {week for index, week in enumerate(weeks) if index % 5 in {0, 1, 2}}
    val_weeks = {week for index, week in enumerate(weeks) if index % 5 == 3}
    test_weeks = {week for index, week in enumerate(weeks) if index % 5 == 4}
    return {
        "train": [row for row in scoped_rows if str(row["semana_inicio"]) in train_weeks],
        "val": [row for row in scoped_rows if str(row["semana_inicio"]) in val_weeks],
        "test": [row for row in scoped_rows if str(row["semana_inicio"]) in test_weeks],
        "train_val": [row for row in scoped_rows if str(row["semana_inicio"]) in train_weeks | val_weeks],
        "all": scoped_rows,
    }


@dataclass
class ModelEquation:
    feature_names: list[str]
    media_feature_names: list[str]
    intercept_log: float
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    coefficients_raw: dict[str, float]
    coefficients_standardized: dict[str, float]

    def predict_log(
        self,
        row: dict[str, Any],
        override_values: dict[str, float] | None = None,
    ) -> float:
        overrides = override_values or {}
        value = self.intercept_log
        for feature in self.feature_names:
            raw_x = overrides.get(feature, model_feature_value(row, feature))
            standardized_x = (
                raw_x - self.feature_means.get(feature, 0.0)
            ) / self.feature_stds.get(feature, 1.0)
            value += self.coefficients_standardized.get(feature, 0.0) * standardized_x
        return value

    def predict_sales(
        self,
        row: dict[str, Any],
        override_values: dict[str, float] | None = None,
    ) -> float:
        return max(0.0, exp(self.predict_log(row, override_values)) - 1.0)

    def predict_sales_batch(
        self,
        rows: list[dict[str, Any]],
        override_values: dict[str, float] | None = None,
    ) -> list[float]:
        return [self.predict_sales(row, override_values) for row in rows]

    def baseline_media_overrides(self) -> dict[str, float]:
        return {
            feature: self.feature_means.get(feature, 0.0)
            for feature in self.media_feature_names
        }


def build_model_equation(
    model_results: dict[str, Any],
    coefficient_rows: list[dict[str, Any]],
    scoped_rows: list[dict[str, Any]],
) -> tuple[ModelEquation, dict[str, Any]]:
    apply_media_transforms(scoped_rows, model_results)
    feature_names = current_model_features(model_results)
    media_feature_names = list(current_media_feature_map(model_results).values())
    coefficients_raw = {
        str(row["feature"]): safe_float(row.get("coef_raw_feature_scale"))
        for row in coefficient_rows
    }
    coefficients_standardized = {
        str(row["feature"]): safe_float(row.get("coef_standardized"))
        for row in coefficient_rows
    }

    split_rows = split_scope_rows(scoped_rows)
    train_rows = split_rows["train"] or scoped_rows
    intercept_log = average(
        [
            log1p(max(0.0, safe_float(row.get("ventas_reales_model", row.get(TARGET_COLUMN)))))
            for row in train_rows
        ]
    )
    feature_means = {}
    feature_stds = {}
    for feature in feature_names:
        feature_values = [model_feature_value(row, feature) for row in train_rows]
        feature_means[feature] = average(feature_values)
        feature_stds[feature] = std(feature_values)

    beta0_log = intercept_log - sum(
        coefficients_raw.get(feature, 0.0) * feature_means[feature]
        for feature in feature_names
    )

    equation = ModelEquation(
        feature_names=feature_names,
        media_feature_names=media_feature_names,
        intercept_log=intercept_log,
        feature_means=feature_means,
        feature_stds=feature_stds,
        coefficients_raw=coefficients_raw,
        coefficients_standardized=coefficients_standardized,
    )

    reconstructed_predictions = equation.predict_sales_batch(scoped_rows)
    official_predictions = [
        safe_float(row.get("ventas_predichas_model"))
        for row in scoped_rows
    ]
    no_media_predictions = equation.predict_sales_batch(
        scoped_rows,
        override_values=equation.baseline_media_overrides(),
    )
    reconstruction_mae = average(
        [abs(official - recreated) for official, recreated in zip(official_predictions, reconstructed_predictions)]
    )

    beta_summary = {
        "beta0_log": beta0_log,
        "intercept_log_standardized_space": intercept_log,
        "beta0_reference_sales_eur": max(0.0, exp(beta0_log) - 1.0),
        "avg_base_sales_per_observation_eur": average(no_media_predictions),
        "avg_predicted_sales_per_observation_eur": average(official_predictions),
        "observation_count": len(scoped_rows),
        "reconstruction_mae_eur": reconstruction_mae,
    }
    return equation, beta_summary


def prediction_diagnostics(
    raw_predictions: list[dict[str, Any]],
    weekly_predictions: list[dict[str, Any]],
) -> dict[str, float]:
    row_actual = [safe_float(row.get("ventas_reales")) for row in raw_predictions]
    row_predicted = [safe_float(row.get("ventas_predichas")) for row in raw_predictions]
    weekly_actual = [safe_float(row.get("ventas_reales")) for row in weekly_predictions]
    weekly_predicted = [safe_float(row.get("ventas_predichas")) for row in weekly_predictions]
    return {
        "correlation_all": pearson_correlation(row_actual, row_predicted),
        "correlation_weekly": pearson_correlation(weekly_actual, weekly_predicted),
        "avg_residual_eur": average(
            [
                safe_float(row.get("ventas_reales")) - safe_float(row.get("ventas_predichas"))
                for row in raw_predictions
            ]
        ),
    }


def sales_breakdown(
    equation: ModelEquation,
    scoped_rows: list[dict[str, Any]],
) -> dict[str, float]:
    official_predictions = [safe_float(row.get("ventas_predichas_model")) for row in scoped_rows]
    reconstructed_predictions = equation.predict_sales_batch(scoped_rows)
    full_predictions = official_predictions
    observed_sales = sum(safe_float(row.get("ventas_reales_model")) for row in scoped_rows)
    predicted_sales = sum(full_predictions)
    reconstructed_predicted_sales = sum(reconstructed_predictions)
    base_predictions = equation.predict_sales_batch(
        scoped_rows,
        override_values=equation.baseline_media_overrides(),
    )
    incremental_predictions = [
        full - base
        for full, base in zip(full_predictions, base_predictions)
    ]
    base_sales = sum(base_predictions)
    incremental_sales = sum(incremental_predictions)
    decomposition_total = base_sales + incremental_sales
    decomposition_gap_eur = decomposition_total - predicted_sales
    decomposition_gap_pct = (
        decomposition_gap_eur / predicted_sales * 100
        if predicted_sales
        else 0.0
    )
    base_share_pct = (base_sales / predicted_sales * 100) if predicted_sales else 0.0
    incremental_share_pct = (incremental_sales / predicted_sales * 100) if predicted_sales else 0.0
    negative_incremental_values = [value for value in incremental_predictions if value < 0.0]
    business_share = clamp(BASELINE_BUSINESS_SHARE, 0.0, 1.0)
    business_base_sales = predicted_sales * business_share
    business_incremental_sales = predicted_sales - business_base_sales
    business_base_pct = business_share * 100
    business_incremental_pct = 100.0 - business_base_pct
    technical_view = {
        "label": "Descomposicion tecnica del modelo",
        "base_label": "Baseline neutral del modelo",
        "incremental_label": "Incremental estimado sobre baseline neutral",
        "base_eur": base_sales,
        "incremental_eur": incremental_sales,
        "base_pct": base_share_pct,
        "incremental_pct": incremental_share_pct,
        "total_modelado_eur": predicted_sales,
        "note": "Esta lectura depende de la definicion tecnica del baseline del modelo y no equivale directamente a causalidad de negocio.",
    }
    business_view = {
        "label": "Vista orientativa de negocio",
        "base_label": "Base estructural orientativa",
        "incremental_label": "Incremental orientativo",
        "base_eur": business_base_sales,
        "incremental_eur": business_incremental_sales,
        "base_pct": business_base_pct,
        "incremental_pct": business_incremental_pct,
        "total_modelado_eur": predicted_sales,
        "assumption_share": business_share,
        "note": f"Hipotesis orientativa configurable para lectura de direccion: BASELINE_BUSINESS_SHARE = {business_share:.2f}. No sustituye la descomposicion tecnica ni implica causalidad experimental.",
    }

    print("BASE %:", base_share_pct)
    print("INCREMENTAL %:", incremental_share_pct)

    return {
        "ventas_reales_eur": observed_sales,
        "ventas_modeladas_eur": predicted_sales,
        "ventas_modeladas_oficiales_eur": predicted_sales,
        "ventas_modeladas_reconstruidas_eur": reconstructed_predicted_sales,
        "ventas_incrementales_eur": incremental_sales,
        "ventas_base_eur": base_sales,
        "base_organica_eur": base_sales,
        "ventas_incrementales_totales_eur": incremental_sales,
        "total_modelado_eur": predicted_sales,
        "base_total_eur": base_sales,
        "incremental_total_eur": incremental_sales,
        "decomposition_total_eur": decomposition_total,
        "decomposition_gap_eur": decomposition_gap_eur,
        "decomposition_gap_pct": decomposition_gap_pct,
        "incremental_share_pct": incremental_share_pct,
        "base_share_pct": base_share_pct,
        "base_organica_pct": base_share_pct,
        "incremental_pct": incremental_share_pct,
        "base_warning": base_share_pct < 20.0,
        "negative_incremental_observations": len(negative_incremental_values),
        "negative_incremental_total_eur": sum(negative_incremental_values),
        "technical_view": technical_view,
        "business_view": business_view,
        "business_view_share_assumption": business_share,
        "prediction_gap_eur": predicted_sales - observed_sales,
        "prediction_gap_pct": ((predicted_sales - observed_sales) / observed_sales * 100) if observed_sales else 0.0,
        "reconstruction_gap_vs_official_eur": reconstructed_predicted_sales - predicted_sales,
        "reconstruction_gap_vs_official_pct": (
            (reconstructed_predicted_sales - predicted_sales) / predicted_sales * 100
            if predicted_sales
            else 0.0
        ),
    }


def spend_by_channel(
    scoped_rows: list[dict[str, Any]],
    channels: list[str],
) -> dict[str, float]:
    spends = {channel: 0.0 for channel in channels}
    for row in scoped_rows:
        for channel in channels:
            spends[channel] += safe_float(row.get(channel))
    return spends


def classify_channel(
    contribution_pct: float,
    spend_pct: float,
    roi: float,
    roi_reference: float,
    avg_contribution_pct: float,
) -> tuple[str, str]:
    share_gap_pp = contribution_pct - spend_pct
    strong_roi = roi >= roi_reference if roi_reference else roi > 0
    weak_roi = roi <= roi_reference * 0.95 if roi_reference else roi <= 0
    relevant_scale = contribution_pct >= avg_contribution_pct * 0.95 if avg_contribution_pct else contribution_pct > 0

    if strong_roi and share_gap_pp >= 1.0 and relevant_scale:
        return (
            "Potenciar",
            "Aporta mas de lo que pesa en presupuesto y mantiene un ROI estimado por encima de la mediana.",
        )
    if weak_roi and share_gap_pp <= -1.0:
        return (
            "Revisar",
            "Su peso en gasto es superior a su aportacion relativa y el ROI estimado queda por debajo de la mediana.",
        )
    return (
        "Mantener",
        "Su aportacion y su gasto estan razonablemente alineados para el nivel de eficiencia estimado actual.",
    )


def build_channel_metrics(
    contributions: list[dict[str, Any]],
    scoped_rows: list[dict[str, Any]],
    coefficient_rows: list[dict[str, Any]],
    margin_rate: float = DEFAULT_MARGIN_RATE,
) -> list[dict[str, Any]]:
    channels = [str(row["channel"]) for row in contributions]
    spends = spend_by_channel(scoped_rows, channels)
    total_spend = sum(spends.values())
    unique_weeks = len({str(row["semana_inicio"]) for row in scoped_rows}) or 1
    raw_coefficients = {
        str(row["feature"]): safe_float(row.get("coef_raw_feature_scale"))
        for row in coefficient_rows
    }
    standardized_coefficients = {
        str(row["feature"]): safe_float(row.get("coef_standardized"))
        for row in coefficient_rows
    }
    raw_coefficients_by_channel = {
        str(row.get("source_channel")): safe_float(row.get("coef_raw_feature_scale"))
        for row in coefficient_rows
        if str(row.get("source_channel", "")).strip()
    }
    standardized_coefficients_by_channel = {
        str(row.get("source_channel")): safe_float(row.get("coef_standardized"))
        for row in coefficient_rows
        if str(row.get("source_channel", "")).strip()
    }

    raw_rows = []
    roi_values = []
    avg_contribution_pct = 100 / len(contributions) if contributions else 0.0

    for row in contributions:
        channel = str(row["channel"])
        contribution_eur = safe_float(row.get("contribution_eur"))
        contribution_pct = safe_float(row.get("contribution_pct"))
        investment_eur = spends.get(channel, 0.0)
        spend_pct = (investment_eur / total_spend * 100) if total_spend else 0.0
        roi = (contribution_eur / investment_eur) if investment_eur else 0.0
        benefit_eur = contribution_eur - investment_eur
        margin_contribution_eur = contribution_eur * margin_rate
        roi_margin = (margin_contribution_eur / investment_eur) if investment_eur else 0.0
        benefit_margin_eur = margin_contribution_eur - investment_eur
        coefficient_feature = f"log_{channel}"
        coefficient_raw = raw_coefficients_by_channel.get(channel, raw_coefficients.get(coefficient_feature, 0.0))
        coefficient_standardized = standardized_coefficients_by_channel.get(
            channel,
            standardized_coefficients.get(coefficient_feature, 0.0),
        )
        roi_values.append(roi)
        raw_rows.append(
            {
                "channel": channel,
                "investment_eur": investment_eur,
                "average_weekly_investment_eur": investment_eur / unique_weeks,
                "spend_pct": spend_pct,
                "contribution_eur": contribution_eur,
                "contribution_pct": contribution_pct,
                "share_gap_pp": contribution_pct - spend_pct,
                "roi": roi,
                "benefit_eur": benefit_eur,
                "margin_rate": margin_rate,
                "margin_contribution_eur": margin_contribution_eur,
                "roi_margin": roi_margin,
                "benefit_margin_eur": benefit_margin_eur,
                "coefficient_raw_feature_scale": coefficient_raw,
                "coefficient_standardized": coefficient_standardized,
                "avg_contribution_pct": avg_contribution_pct,
            }
        )

    roi_reference = median(roi_values) if roi_values else 0.0
    for row in raw_rows:
        recommendation, reason = classify_channel(
            contribution_pct=row["contribution_pct"],
            spend_pct=row["spend_pct"],
            roi=row["roi"],
            roi_reference=roi_reference,
            avg_contribution_pct=row["avg_contribution_pct"],
        )
        row["recommendation"] = recommendation
        row["recommendation_reason"] = reason
        row["roi_reference"] = roi_reference
        row.pop("avg_contribution_pct", None)

    total_positive_roi_margin = sum(max(row["roi_margin"], 0.0) for row in raw_rows)
    max_positive_roi_margin = max((max(row["roi_margin"], 0.0) for row in raw_rows), default=0.0)
    share_gap_reference = median([row["share_gap_pp"] for row in raw_rows]) if raw_rows else 0.0
    roi_margin_reference = median([row["roi_margin"] for row in raw_rows]) if raw_rows else 0.0
    for row in raw_rows:
        positive_roi_margin = max(row["roi_margin"], 0.0)
        row["roi_margin_relative_pct"] = (
            positive_roi_margin / total_positive_roi_margin * 100
            if total_positive_roi_margin
            else 0.0
        )
        row["roi_margin_relative_index"] = (
            positive_roi_margin / max_positive_roi_margin * 100
            if max_positive_roi_margin
            else 0.0
        )
        row["share_gap_reference_pp"] = share_gap_reference
        row["share_gap_vs_median_pp"] = row["share_gap_pp"] - share_gap_reference
        row["roi_margin_reference"] = roi_margin_reference
        row["roi_margin_vs_median"] = row["roi_margin"] - roi_margin_reference

    return raw_rows


def build_annual_summary(
    scoped_rows: list[dict[str, Any]],
    channels: list[str],
    full_predictions: list[float],
    base_predictions: list[float],
    margin_rate: float = DEFAULT_MARGIN_RATE,
) -> list[dict[str, Any]]:
    annual: dict[str, dict[str, float]] = {}
    for row, full_prediction, base_prediction in zip(scoped_rows, full_predictions, base_predictions):
        year = str(row["semana_inicio"])[:4]
        if year not in annual:
            annual[year] = {
                "year": year,
                "investment_eur": 0.0,
                "observed_sales_eur": 0.0,
                "predicted_sales_eur": 0.0,
                "base_sales_eur": 0.0,
                "incremental_sales_eur": 0.0,
            }
        investment = sum(safe_float(row.get(channel)) for channel in channels)
        incremental = full_prediction - base_prediction
        annual[year]["investment_eur"] += investment
        annual[year]["observed_sales_eur"] += safe_float(row.get("ventas_reales_model"))
        annual[year]["predicted_sales_eur"] += full_prediction
        annual[year]["base_sales_eur"] += base_prediction
        annual[year]["incremental_sales_eur"] += incremental

    rows = []
    for year in sorted(annual):
        row = annual[year]
        row["benefit_eur"] = row["incremental_sales_eur"] - row["investment_eur"]
        row["roi"] = (
            row["incremental_sales_eur"] / row["investment_eur"]
            if row["investment_eur"]
            else 0.0
        )
        row["margin_rate"] = margin_rate
        row["margin_contribution_eur"] = row["incremental_sales_eur"] * margin_rate
        row["benefit_margin_eur"] = row["margin_contribution_eur"] - row["investment_eur"]
        row["roi_margin"] = (
            row["margin_contribution_eur"] / row["investment_eur"]
            if row["investment_eur"]
            else 0.0
        )
        row["incremental_share_pct"] = (
            row["incremental_sales_eur"] / row["predicted_sales_eur"] * 100
            if row["predicted_sales_eur"]
            else 0.0
        )
        row["base_share_pct"] = (
            row["base_sales_eur"] / row["predicted_sales_eur"] * 100
            if row["predicted_sales_eur"]
            else 0.0
        )
        rows.append(row)
    return rows


def build_saturation_curve(
    channel_metric: dict[str, Any],
    weekly_rows: list[dict[str, Any]],
    n_points: int = 60,
) -> dict[str, Any]:
    observed_investments = [safe_float(row.get("inversion")) for row in weekly_rows]
    average_investment = average(observed_investments)
    max_investment = max(observed_investments) if observed_investments else 1.0
    coefficient_raw = max(0.0, safe_float(channel_metric.get("coefficient_raw_feature_scale")))
    x_max = max(max_investment * 1.15, average_investment * 1.6, 1.0)
    points = []
    raw_responses = []
    raw_marginals = []
    for index in range(n_points):
        investment = x_max * index / max(1, n_points - 1)
        response = coefficient_raw * log1p(investment)
        marginal = coefficient_raw / (1.0 + investment)
        raw_responses.append(response)
        raw_marginals.append(marginal)
        points.append(
            {
                "investment_eur": investment,
                "response_raw": response,
                "marginal_raw": marginal,
            }
        )

    max_response = max(raw_responses) if raw_responses else 1.0
    max_marginal = max(raw_marginals) if raw_marginals else 1.0
    for point in points:
        point["response_index"] = point["response_raw"] / max_response * 100 if max_response else 0.0
        point["marginal_index"] = point["marginal_raw"] / max_marginal * 100 if max_marginal else 0.0

    average_response = coefficient_raw * log1p(average_investment)
    max_response_observed = coefficient_raw * log1p(max_investment)
    return {
        "points": points,
        "average_investment_eur": average_investment,
        "max_observed_investment_eur": max_investment,
        "average_response_index": average_response / max_response * 100 if max_response else 0.0,
        "max_observed_response_index": max_response_observed / max_response * 100 if max_response else 0.0,
        "curve_max_investment_eur": x_max,
    }


def build_business_metrics(
    predictions: list[dict[str, Any]],
    weekly_predictions: list[dict[str, Any]],
    contributions: list[dict[str, Any]],
    coefficient_rows: list[dict[str, Any]],
    scoped_rows: list[dict[str, Any]],
    model_results: dict[str, Any],
    margin_rate: float = DEFAULT_MARGIN_RATE,
) -> dict[str, Any]:
    equation, beta_summary = build_model_equation(model_results, coefficient_rows, scoped_rows)
    diagnostics = prediction_diagnostics(predictions, weekly_predictions)
    sales_summary = sales_breakdown(equation, scoped_rows)
    channel_metrics = build_channel_metrics(contributions, scoped_rows, coefficient_rows, margin_rate=margin_rate)
    by_channel = {row["channel"]: row for row in channel_metrics}
    full_predictions = [safe_float(row.get("ventas_predichas_model")) for row in scoped_rows]
    base_predictions = equation.predict_sales_batch(
        scoped_rows,
        override_values=equation.baseline_media_overrides(),
    )
    annual_summary = build_annual_summary(
        scoped_rows,
        [str(row["channel"]) for row in contributions],
        full_predictions,
        base_predictions,
        margin_rate=margin_rate,
    )

    total_investment = sum(row["investment_eur"] for row in channel_metrics)
    total_contribution = sum(row["contribution_eur"] for row in channel_metrics)
    total_benefit = total_contribution - total_investment
    total_roi = total_contribution / total_investment if total_investment else 0.0
    total_net_return = total_benefit / total_investment if total_investment else 0.0
    total_margin_contribution = total_contribution * margin_rate
    total_benefit_margin = total_margin_contribution - total_investment
    total_roi_margin = total_margin_contribution / total_investment if total_investment else 0.0
    total_net_return_margin = total_benefit_margin / total_investment if total_investment else 0.0

    potenciar = [row for row in channel_metrics if row["recommendation"] == "Potenciar"]
    mantener = [row for row in channel_metrics if row["recommendation"] == "Mantener"]
    revisar = [row for row in channel_metrics if row["recommendation"] == "Revisar"]
    most_underinvested = max(channel_metrics, key=lambda row: row["share_gap_pp"]) if channel_metrics else None
    most_overinvested = min(channel_metrics, key=lambda row: row["share_gap_pp"]) if channel_metrics else None
    strongest_margin_channel = max(channel_metrics, key=lambda row: row["roi_margin"]) if channel_metrics else None
    share_gap_median = median([row["share_gap_pp"] for row in channel_metrics]) if channel_metrics else 0.0
    roi_margin_median = median([row["roi_margin"] for row in channel_metrics]) if channel_metrics else 0.0
    best_year = max(annual_summary, key=lambda row: row["benefit_eur"]) if annual_summary else None
    strongest_roi_year = max(annual_summary, key=lambda row: row["roi"]) if annual_summary else None
    best_year_margin = max(annual_summary, key=lambda row: row["benefit_margin_eur"]) if annual_summary else None
    strongest_margin_roi_year = max(annual_summary, key=lambda row: row["roi_margin"]) if annual_summary else None

    return {
        "sales_summary": sales_summary,
        "diagnostics": diagnostics,
        "beta_summary": beta_summary,
        "channel_metrics": channel_metrics,
        "media_coefficients": channel_metrics,
        "by_channel": by_channel,
        "annual_summary": annual_summary,
        "margin_rate": margin_rate,
        "best_year": best_year,
        "strongest_roi_year": strongest_roi_year,
        "best_year_margin": best_year_margin,
        "strongest_margin_roi_year": strongest_margin_roi_year,
        "total_investment_eur": total_investment,
        "total_contribution_eur": total_contribution,
        "total_benefit_eur": total_benefit,
        "total_roi_estimated": total_roi,
        "total_net_return_estimated": total_net_return,
        "total_margin_contribution_eur": total_margin_contribution,
        "total_benefit_margin_eur": total_benefit_margin,
        "total_roi_margin": total_roi_margin,
        "total_net_return_margin": total_net_return_margin,
        "roi_reference": channel_metrics[0]["roi_reference"] if channel_metrics else 0.0,
        "share_gap_median_pp": share_gap_median,
        "roi_margin_median": roi_margin_median,
        "potenciar_channels": potenciar,
        "mantener_channels": mantener,
        "revisar_channels": revisar,
        "most_underinvested": most_underinvested,
        "most_overinvested": most_overinvested,
        "strongest_margin_channel": strongest_margin_channel,
    }
