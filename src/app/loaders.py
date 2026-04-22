"""Data loaders for the Streamlit MMM app.

The app consumes previously generated outputs. It does not retrain the model
and does not modify the validated dataset.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "mmm_dataset_semanal_ciudad.csv"
MODEL_RESULTS_PATH = PROJECT_ROOT / "outputs" / "model_results.json"
CONTRIBUTIONS_PATH = PROJECT_ROOT / "outputs" / "channel_contributions.csv"
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "model_predictions.csv"
COEFFICIENTS_PATH = PROJECT_ROOT / "outputs" / "model_coefficients.csv"
COVERAGE_PATH = PROJECT_ROOT / "outputs" / "check_cobertura.csv"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
MODELED_CITIES = {"Barcelona", "Bilbao", "Madrid", "Sevilla", "Valencia"}


def required_paths() -> list[Path]:
    return [
        DATASET_PATH,
        MODEL_RESULTS_PATH,
        CONTRIBUTIONS_PATH,
        PREDICTIONS_PATH,
        COEFFICIENTS_PATH,
        COVERAGE_PATH,
    ]


def missing_paths() -> list[Path]:
    return [path for path in required_paths() if not path.exists()]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = []
        for row in csv.DictReader(handle):
            converted = {}
            for key, value in row.items():
                converted[key] = convert_value(value)
            rows.append(converted)
        return rows


def convert_value(value: str) -> Any:
    if value is None:
        return ""
    text = str(value).strip()
    if text == "":
        return ""
    try:
        if any(char in text for char in [".", "e", "E"]):
            return float(text)
        return int(text)
    except ValueError:
        return text


def load_model_results() -> dict[str, Any]:
    return read_json(MODEL_RESULTS_PATH)


def load_contributions() -> list[dict[str, Any]]:
    rows = read_csv_rows(CONTRIBUTIONS_PATH)
    return sorted(rows, key=lambda row: float(row.get("contribution_pct", 0)), reverse=True)


def load_coverage() -> dict[str, Any]:
    rows = read_csv_rows(COVERAGE_PATH)
    return rows[0] if rows else {}


def load_predictions() -> list[dict[str, Any]]:
    return read_csv_rows(PREDICTIONS_PATH)


def load_coefficients() -> list[dict[str, Any]]:
    return read_csv_rows(COEFFICIENTS_PATH)


def modeled_scope_dataset_rows() -> list[dict[str, Any]]:
    prediction_rows = {
        (str(row["semana_inicio"]), str(row["ciudad"])): row
        for row in load_predictions()
    }

    rows: list[dict[str, Any]] = []
    with DATASET_PATH.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (str(row["semana_inicio"]), str(row["ciudad"]))
            if key not in prediction_rows:
                continue
            converted = {}
            for column, value in row.items():
                converted[column] = convert_value(value)
            prediction = prediction_rows[key]
            converted["ventas_reales_model"] = float(prediction.get("ventas_reales", 0.0))
            converted["ventas_predichas_model"] = float(prediction.get("ventas_predichas", 0.0))
            converted["residuo_model"] = float(prediction.get("residuo", 0.0))
            rows.append(converted)
    return rows


def prediction_series() -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for row in load_predictions():
        week = str(row["semana_inicio"])
        if week not in rows:
            rows[week] = {
                "semana_inicio": week,
                "ventas_reales": 0.0,
                "ventas_predichas": 0.0,
            }
        rows[week]["ventas_reales"] += float(row.get("ventas_reales", 0.0))
        rows[week]["ventas_predichas"] += float(row.get("ventas_predichas", 0.0))
    return [rows[week] for week in sorted(rows)]


def summarize_dataset() -> dict[str, Any]:
    cities = set()
    weeks = set()
    modeled_cities = set()
    media_columns: set[str] = set()
    total_sales = 0.0
    first_week = None
    last_week = None

    with DATASET_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        media_columns = {column for column in fieldnames if column.startswith("inv_")}
        for row in reader:
            city = row["ciudad"]
            week = row["semana_inicio"]
            sales = float(row["ventas_netas_sin_iva_eur"])
            cities.add(city)
            weeks.add(week)
            total_sales += sales
            if sales > 0:
                modeled_cities.add(city)
            first_week = week if first_week is None else min(first_week, week)
            last_week = week if last_week is None else max(last_week, week)

    return {
        "cities": sorted(cities),
        "modeled_cities": sorted(modeled_cities),
        "weeks": sorted(weeks),
        "n_cities": len(cities),
        "n_modeled_cities": len(modeled_cities),
        "n_weeks": len(weeks),
        "first_week": first_week,
        "last_week": last_week,
        "media_columns": sorted(media_columns),
        "total_sales": total_sales,
    }


def contribution_by_channel() -> dict[str, float]:
    return {
        str(row["channel"]): float(row["contribution_eur"])
        for row in load_contributions()
    }


def weekly_channel_series(channel: str) -> list[dict[str, Any]]:
    """Build a lightweight historical channel view from model inputs.

    This is descriptive, not a causal simulator.
    """

    rows: dict[str, dict[str, float]] = {}
    with DATASET_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            city = row["ciudad"]
            if city not in MODELED_CITIES:
                continue
            week = row["semana_inicio"]
            if week not in rows:
                rows[week] = {"semana_inicio": week, "inversion": 0.0, "ventas": 0.0}
            rows[week]["inversion"] += float(row.get(channel, 0.0))
            rows[week]["ventas"] += float(row.get("ventas_netas_sin_iva_eur", 0.0))
    return [rows[week] for week in sorted(rows)]


def weekly_multi_channel_series(channels: list[str]) -> list[dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    with DATASET_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            city = row["ciudad"]
            if city not in MODELED_CITIES:
                continue
            week = row["semana_inicio"]
            if week not in rows:
                rows[week] = {"semana_inicio": week}
                for channel in channels:
                    rows[week][channel] = 0.0
            for channel in channels:
                rows[week][channel] += float(row.get(channel, 0.0))
    return [rows[week] for week in sorted(rows)]


def plot_paths() -> dict[str, Path]:
    return {
        "real_vs_predicho": PLOTS_DIR / "real_vs_predicho.png",
        "contribucion_canales": PLOTS_DIR / "contribucion_canales.png",
        "evolucion_top2": PLOTS_DIR / "evolucion_top2_canales.png",
    }
