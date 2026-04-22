"""Build the phase-2 weekly city-level MMM dataset for K-MODA.

This pipeline deliberately avoids joining ``pedidos`` with ``ventas_lineas`` at
row level. The audit sample showed a 1:1 alignment, and joining both large
transactional files would add duplication risk without adding information needed
for a city-week MMM. Sales are therefore aggregated directly from
``ventas_lineas.csv`` using ``venta_neta_sin_iva_eur``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "out_csv_final (2)"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "mmm_dataset_semanal_ciudad.csv"
DEFAULT_VALIDATION_REPORT = PROJECT_ROOT / "reports" / "validacion_dataset_mmm.md"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

EXPECTED_CITIES = [
    "A Coruna",
    "Barcelona",
    "Bilbao",
    "Madrid",
    "Malaga",
    "Murcia",
    "Palma",
    "Sevilla",
    "Valencia",
    "Zaragoza",
]

SALES_REQUIRED_COLUMNS = {
    "id_linea",
    "id_pedido",
    "fecha_venta",
    "ciudad",
    "venta_neta_sin_iva_eur",
}

SALES_SUM_COLUMNS = {
    "ventas_netas_sin_iva_eur",
    "ventas_brutas_eur",
    "coste_produccion_eur",
    "unidades",
    "lineas_venta",
}

TRAFFIC_SUM_COLUMNS = [
    "visitas_tienda",
    "pedidos_tienda",
    "pedidos_click_collect",
    "sesiones_web",
    "pedidos_online",
]

CALENDAR_FLAG_COLUMNS = [
    "fin_de_semana",
    "payday_flag",
    "rebajas_flag",
    "black_friday_flag",
    "navidad_flag",
    "semana_santa_flag",
    "vacaciones_escolares_flag",
    "festivo_local_flag",
    "incidencia_ecommerce_flag",
]

CALENDAR_AVG_COLUMNS = [
    "temperatura_media_c",
    "lluvia_indice",
    "turismo_indice",
]


def open_csv(path: Path):
    return path.open("r", encoding="utf-8-sig", errors="replace", newline="")


def parse_date(value: str) -> date:
    return datetime.strptime(value[:10], "%Y-%m-%d").date()


def week_start(value: str | date) -> date:
    parsed = value if isinstance(value, date) else parse_date(value)
    return parsed - timedelta(days=parsed.weekday())


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or str(value).strip() == "":
            return default
        return float(value)
    except ValueError:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or str(value).strip() == "":
            return default
        return int(float(value))
    except ValueError:
        return default


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_text = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_text).strip("_").lower()
    return ascii_text or "unknown"


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def assert_columns(path: Path, required_columns: set[str]) -> list[str]:
    with open_csv(path) as handle:
        reader = csv.reader(handle)
        header = next(reader)
    missing = sorted(required_columns - set(header))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return header


def read_calendar(data_dir: Path) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    list[str],
    list[str],
    dict[str, Any],
]:
    path = data_dir / "calendario_ciudad.csv"
    required = {"fecha", "ciudad", *CALENDAR_FLAG_COLUMNS, *CALENDAR_AVG_COLUMNS}
    assert_columns(path, required)

    weekly: dict[tuple[str, str], dict[str, Any]] = {}
    avg_values: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    cities: set[str] = set()
    weeks: set[str] = set()
    duplicate_day_keys = 0
    day_keys: set[tuple[str, str]] = set()
    date_min: date | None = None
    date_max: date | None = None

    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            day = parse_date(row["fecha"])
            city = row["ciudad"].strip()
            day_key = (day.isoformat(), city)
            if day_key in day_keys:
                duplicate_day_keys += 1
            day_keys.add(day_key)
            cities.add(city)
            date_min = day if date_min is None else min(date_min, day)
            date_max = day if date_max is None else max(date_max, day)

            start = week_start(day)
            week = start.isoformat()
            weeks.add(week)
            key = (week, city)
            if key not in weekly:
                weekly[key] = {
                    "semana_inicio": week,
                    "semana_fin": (start + timedelta(days=6)).isoformat(),
                    "ciudad": city,
                    "cal_dias_observados": 0,
                }
                for column in CALENDAR_FLAG_COLUMNS:
                    base_name = column.removesuffix("_flag")
                    weekly[key][f"cal_dias_{base_name}"] = 0
                    weekly[key][f"cal_flag_{base_name}_semana"] = 0

            weekly[key]["cal_dias_observados"] += 1
            for column in CALENDAR_FLAG_COLUMNS:
                base_name = column.removesuffix("_flag")
                flag_value = safe_int(row.get(column))
                weekly[key][f"cal_dias_{base_name}"] += flag_value
                weekly[key][f"cal_flag_{base_name}_semana"] = max(
                    weekly[key][f"cal_flag_{base_name}_semana"],
                    1 if flag_value else 0,
                )
            for column in CALENDAR_AVG_COLUMNS:
                avg_values[key][column].append(safe_float(row.get(column)))

    for key, column_values in avg_values.items():
        for column, values in column_values.items():
            weekly[key][f"cal_media_{column}"] = round(sum(values) / len(values), 6) if values else ""

    summary = {
        "date_min": date_min.isoformat() if date_min else "",
        "date_max": date_max.isoformat() if date_max else "",
        "weeks": len(weeks),
        "cities": sorted(cities),
        "duplicate_day_city_keys": duplicate_day_keys,
    }
    return weekly, sorted(weeks), sorted(cities), summary


def aggregate_sales(data_dir: Path) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, Any]]:
    path = data_dir / "ventas_lineas.csv"
    assert_columns(path, SALES_REQUIRED_COLUMNS)

    weekly: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    source_total_net = 0.0
    rows = 0
    negative_net_rows = 0
    missing_city_rows = 0
    missing_date_rows = 0
    date_min: date | None = None
    date_max: date | None = None
    cities: set[str] = set()

    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows += 1
            if not row.get("fecha_venta"):
                missing_date_rows += 1
                continue
            if not row.get("ciudad"):
                missing_city_rows += 1
                continue

            day = parse_date(row["fecha_venta"])
            city = row["ciudad"].strip()
            start = week_start(day).isoformat()
            key = (start, city)
            net = safe_float(row.get("venta_neta_sin_iva_eur"))
            gross = safe_float(row.get("pvp_bruto_eur"))
            cost = safe_float(row.get("coste_produccion_eur"))
            units = safe_float(row.get("cantidad_unidades"))

            if net < 0:
                negative_net_rows += 1
            source_total_net += net
            date_min = day if date_min is None else min(date_min, day)
            date_max = day if date_max is None else max(date_max, day)
            cities.add(city)

            weekly[key]["ventas_netas_sin_iva_eur"] += net
            weekly[key]["ventas_brutas_eur"] += gross
            weekly[key]["coste_produccion_eur"] += cost
            weekly[key]["unidades"] += units
            weekly[key]["lineas_venta"] += 1

    summary = {
        "source_rows": rows,
        "source_total_net_eur": round(source_total_net, 6),
        "negative_net_rows": negative_net_rows,
        "missing_city_rows": missing_city_rows,
        "missing_date_rows": missing_date_rows,
        "date_min": date_min.isoformat() if date_min else "",
        "date_max": date_max.isoformat() if date_max else "",
        "cities_observed": sorted(cities),
        "weekly_groups": len(weekly),
        "monetary_field": "venta_neta_sin_iva_eur",
    }
    return {key: dict(values) for key, values in weekly.items()}, summary


def aggregate_traffic(data_dir: Path) -> tuple[dict[tuple[str, str], dict[str, float]], dict[str, Any]]:
    path = data_dir / "trafico_tienda_web_diario.csv"
    assert_columns(path, {"fecha", "ciudad", *TRAFFIC_SUM_COLUMNS})

    weekly: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    rows = 0
    duplicate_day_keys = 0
    day_keys: set[tuple[str, str]] = set()

    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows += 1
            day = parse_date(row["fecha"])
            city = row["ciudad"].strip()
            day_key = (day.isoformat(), city)
            if day_key in day_keys:
                duplicate_day_keys += 1
            day_keys.add(day_key)
            key = (week_start(day).isoformat(), city)
            for column in TRAFFIC_SUM_COLUMNS:
                weekly[key][f"trafico_{column}"] += safe_float(row.get(column))

    for values in weekly.values():
        visitas = values.get("trafico_visitas_tienda", 0.0)
        pedidos_tienda = values.get("trafico_pedidos_tienda", 0.0)
        sesiones = values.get("trafico_sesiones_web", 0.0)
        pedidos_online = values.get("trafico_pedidos_online", 0.0)
        values["trafico_tasa_conversion_tienda_pct"] = (
            pedidos_tienda / visitas if visitas else ""
        )
        values["trafico_tasa_conversion_web_pct"] = pedidos_online / sesiones if sesiones else ""

    summary = {
        "source_rows": rows,
        "weekly_groups": len(weekly),
        "duplicate_day_city_keys": duplicate_day_keys,
    }
    return {key: dict(values) for key, values in weekly.items()}, summary


def aggregate_media(data_dir: Path) -> tuple[
    dict[tuple[str, str], dict[str, float]],
    list[str],
    dict[str, Any],
]:
    path = data_dir / "inversion_medios_semanal.csv"
    assert_columns(path, {"semana_inicio", "ciudad", "canal_medio", "inversion_eur"})

    weekly: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    channels: dict[str, str] = {}
    source_total = 0.0
    rows = 0
    negative_rows = 0
    cities: set[str] = set()
    weeks: set[str] = set()

    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows += 1
            city = row["ciudad"].strip()
            week = week_start(row["semana_inicio"]).isoformat()
            channel_slug = slugify(row["canal_medio"])
            column = f"inv_{channel_slug}_eur"
            channels[row["canal_medio"]] = column
            investment = safe_float(row.get("inversion_eur"))
            if investment < 0:
                negative_rows += 1
            source_total += investment
            cities.add(city)
            weeks.add(week)
            weekly[(week, city)][column] += investment

    summary = {
        "source_rows": rows,
        "source_total_investment_eur": round(source_total, 6),
        "negative_investment_rows": negative_rows,
        "weekly_groups": len(weekly),
        "weeks": len(weeks),
        "cities": sorted(cities),
        "channels": channels,
    }
    return {key: dict(values) for key, values in weekly.items()}, sorted(set(channels.values())), summary


def sample_validate_pedidos_vs_lineas(data_dir: Path, sample_size: int = 100_000) -> dict[str, Any]:
    pedidos_path = data_dir / "pedidos.csv"
    lineas_path = data_dir / "ventas_lineas.csv"
    assert_columns(pedidos_path, {"id_pedido", "fecha_pedido", "id_cliente", "ciudad", "canal_venta"})
    assert_columns(lineas_path, {"id_pedido", "fecha_venta", "id_cliente", "ciudad", "canal_venta"})

    mismatch_counts = Counter()
    compared = 0

    with open_csv(pedidos_path) as pedidos_handle, open_csv(lineas_path) as lineas_handle:
        pedidos_reader = csv.DictReader(pedidos_handle)
        lineas_reader = csv.DictReader(lineas_handle)
        for compared, (pedido, linea) in enumerate(zip(pedidos_reader, lineas_reader), start=1):
            if compared > sample_size:
                compared -= 1
                break
            if pedido["id_pedido"] != linea["id_pedido"]:
                mismatch_counts["id_pedido"] += 1
            if pedido["fecha_pedido"] != linea["fecha_venta"]:
                mismatch_counts["fecha"] += 1
            if pedido["id_cliente"] != linea["id_cliente"]:
                mismatch_counts["id_cliente"] += 1
            if pedido["ciudad"] != linea["ciudad"]:
                mismatch_counts["ciudad"] += 1
            if pedido["canal_venta"] != linea["canal_venta"]:
                mismatch_counts["canal_venta"] += 1

    return {
        "sample_size_requested": sample_size,
        "rows_compared": compared,
        "mismatch_counts": dict(mismatch_counts),
        "sample_alignment_ok": not mismatch_counts,
        "decision": "Do not join pedidos with ventas_lineas for MMM; aggregate ventas_lineas directly.",
    }


def build_master_rows(
    weeks: list[str],
    cities: list[str],
    calendar_weekly: dict[tuple[str, str], dict[str, Any]],
    sales_weekly: dict[tuple[str, str], dict[str, float]],
    traffic_weekly: dict[tuple[str, str], dict[str, float]],
    media_weekly: dict[tuple[str, str], dict[str, float]],
    media_columns: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []

    calendar_columns = []
    if calendar_weekly:
        first_calendar = next(iter(calendar_weekly.values()))
        calendar_columns = [
            column
            for column in first_calendar
            if column not in {"semana_inicio", "semana_fin", "ciudad"}
        ]

    traffic_columns = [
        *(f"trafico_{column}" for column in TRAFFIC_SUM_COLUMNS),
        "trafico_tasa_conversion_tienda_pct",
        "trafico_tasa_conversion_web_pct",
    ]

    columns = [
        "semana_inicio",
        "semana_fin",
        "anio_iso",
        "semana_iso",
        "ciudad",
        "ventas_netas_sin_iva_eur",
        "ventas_brutas_eur",
        "coste_produccion_eur",
        "unidades",
        "lineas_venta",
        *traffic_columns,
        *calendar_columns,
        *media_columns,
    ]

    for city in cities:
        for week in weeks:
            start = parse_date(week)
            iso_year, iso_week, _ = start.isocalendar()
            key = (week, city)
            row: dict[str, Any] = {
                "semana_inicio": week,
                "semana_fin": (start + timedelta(days=6)).isoformat(),
                "anio_iso": iso_year,
                "semana_iso": iso_week,
                "ciudad": city,
            }

            sales_values = sales_weekly.get(key, {})
            for column in SALES_SUM_COLUMNS:
                row[column] = round(float(sales_values.get(column, 0.0)), 6)

            traffic_values = traffic_weekly.get(key, {})
            for column in traffic_columns:
                value = traffic_values.get(column, 0.0)
                row[column] = "" if value == "" else round(float(value), 6)

            calendar_values = calendar_weekly.get(key, {})
            for column in calendar_columns:
                value = calendar_values.get(column, "")
                row[column] = "" if value == "" else round(float(value), 6)

            media_values = media_weekly.get(key, {})
            for column in media_columns:
                row[column] = round(float(media_values.get(column, 0.0)), 6)

            rows.append(row)

    return rows, columns


def compute_null_checks(rows: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    expected_nullable = {
        "trafico_tasa_conversion_tienda_pct": "Esperado si visitas_tienda = 0.",
        "trafico_tasa_conversion_web_pct": "Esperado si sesiones_web = 0.",
    }
    checks = []
    total_rows = len(rows)
    for column in columns:
        null_count = sum(1 for row in rows if row.get(column, "") in {"", None})
        checks.append(
            {
                "columna": column,
                "nulos": null_count,
                "porcentaje_nulos": round(null_count / total_rows * 100, 6) if total_rows else 0,
                "nulo_esperado": "si" if column in expected_nullable else "no",
                "criterio": expected_nullable.get(column, "No esperado en dataset maestro."),
            }
        )
    return checks


def describe_columns(rows: list[dict[str, Any]], columns: list[str]) -> list[dict[str, Any]]:
    descriptions = []
    for column in columns:
        values = []
        for row in rows:
            value = row.get(column, "")
            if value in {"", None}:
                continue
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                values = []
                break
        if not values:
            continue
        values_sorted = sorted(values)
        descriptions.append(
            {
                "columna": column,
                "count": len(values),
                "min": round(values_sorted[0], 6),
                "mean": round(sum(values) / len(values), 6),
                "max": round(values_sorted[-1], 6),
            }
        )
    return descriptions


def validate_master(
    rows: list[dict[str, Any]],
    columns: list[str],
    weeks: list[str],
    cities: list[str],
    sales_summary: dict[str, Any],
    media_summary: dict[str, Any],
    media_columns: list[str],
) -> dict[str, Any]:
    key_counts = Counter((row["semana_inicio"], row["ciudad"]) for row in rows)
    duplicate_keys = [key for key, count in key_counts.items() if count > 1]
    expected_rows = len(weeks) * len(cities)

    dataset_sales_total = sum(float(row["ventas_netas_sin_iva_eur"]) for row in rows)
    dataset_media_total = sum(
        sum(float(row[column]) for column in media_columns)
        for row in rows
    )
    sales_diff = dataset_sales_total - float(sales_summary["source_total_net_eur"])
    media_diff = dataset_media_total - float(media_summary["source_total_investment_eur"])

    negative_sales_rows = sum(1 for row in rows if float(row["ventas_netas_sin_iva_eur"]) < 0)
    negative_media_cells = sum(
        1
        for row in rows
        for column in media_columns
        if float(row[column]) < 0
    )

    null_checks = compute_null_checks(rows, columns)
    descriptions = describe_columns(
        rows,
        [
            "ventas_netas_sin_iva_eur",
            "unidades",
            "trafico_visitas_tienda",
            "trafico_sesiones_web",
            "cal_dias_festivo_local",
            *media_columns,
        ],
    )

    coverage = {
        "n_weeks": len(weeks),
        "n_cities": len(cities),
        "expected_rows": expected_rows,
        "actual_rows": len(rows),
        "duplicate_week_city_keys": len(duplicate_keys),
        "first_week": weeks[0] if weeks else "",
        "last_week": weeks[-1] if weeks else "",
        "cities": cities,
    }
    totals = {
        "source_sales_net_eur": round(float(sales_summary["source_total_net_eur"]), 6),
        "dataset_sales_net_eur": round(dataset_sales_total, 6),
        "sales_difference_eur": round(sales_diff, 6),
        "source_investment_eur": round(float(media_summary["source_total_investment_eur"]), 6),
        "dataset_investment_eur": round(dataset_media_total, 6),
        "investment_difference_eur": round(media_diff, 6),
        "tolerance_eur": 0.01,
    }
    integrity = {
        "negative_sales_rows": negative_sales_rows,
        "source_negative_sales_rows": sales_summary["negative_net_rows"],
        "negative_media_cells": negative_media_cells,
        "source_negative_investment_rows": media_summary["negative_investment_rows"],
        "sales_totals_ok": abs(sales_diff) <= 0.01,
        "investment_totals_ok": abs(media_diff) <= 0.01,
        "coverage_ok": expected_rows == len(rows),
        "unique_key_ok": not duplicate_keys,
    }
    return {
        "coverage": coverage,
        "totals": totals,
        "integrity": integrity,
        "null_checks": null_checks,
        "descriptions": descriptions,
    }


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


def write_validation_report(
    path: Path,
    dataset_path: Path,
    validation: dict[str, Any],
    sales_summary: dict[str, Any],
    traffic_summary: dict[str, Any],
    calendar_summary: dict[str, Any],
    media_summary: dict[str, Any],
    pedidos_sample: dict[str, Any],
) -> None:
    coverage = validation["coverage"]
    totals = validation["totals"]
    integrity = validation["integrity"]

    lines = [
        "# Validación del dataset MMM semanal-ciudad",
        "",
        f"Dataset validado: `{dataset_path}`",
        "",
        "## Cobertura",
        "",
        markdown_table(
            ["métrica", "valor"],
            [
                ["semanas", coverage["n_weeks"]],
                ["ciudades", coverage["n_cities"]],
                ["filas esperadas", coverage["expected_rows"]],
                ["filas reales", coverage["actual_rows"]],
                ["duplicados semana-ciudad", coverage["duplicate_week_city_keys"]],
                ["primera semana", coverage["first_week"]],
                ["última semana", coverage["last_week"]],
                ["ciudades", ", ".join(coverage["cities"])],
            ],
        ),
        "",
        "## Totales de control",
        "",
        markdown_table(
            ["control", "origen", "dataset", "diferencia", "tolerancia"],
            [
                [
                    "ventas netas sin IVA",
                    totals["source_sales_net_eur"],
                    totals["dataset_sales_net_eur"],
                    totals["sales_difference_eur"],
                    totals["tolerance_eur"],
                ],
                [
                    "inversión medios",
                    totals["source_investment_eur"],
                    totals["dataset_investment_eur"],
                    totals["investment_difference_eur"],
                    totals["tolerance_eur"],
                ],
            ],
        ),
        "",
        "## Integridad",
        "",
        markdown_table(
            ["validación", "resultado"],
            [
                ["clave única semana_inicio+ciudad", integrity["unique_key_ok"]],
                ["cobertura completa semana x ciudad", integrity["coverage_ok"]],
                ["ventas no negativas en dataset", integrity["negative_sales_rows"] == 0],
                ["inversión no negativa en dataset", integrity["negative_media_cells"] == 0],
                ["totales ventas conservados", integrity["sales_totals_ok"]],
                ["totales inversión conservados", integrity["investment_totals_ok"]],
            ],
        ),
        "",
        "## Advertencias de modelado",
        "",
        (
            "Las ventas agregadas desde `ventas_lineas.csv` aparecen solo en "
            f"{len(sales_summary['cities_observed'])} ciudades: "
            f"{', '.join(sales_summary['cities_observed'])}. "
            "La malla final conserva las 10 ciudades porque calendario, tráfico e inversión sí cubren las 10. "
            "Las ciudades sin ventas quedan con ceros estructurales en la variable objetivo y deben tratarse "
            "explícitamente en Fase 3."
        ),
        "",
        "## Control de pedidos vs ventas_lineas",
        "",
        (
            "No se realiza join transaccional entre `pedidos.csv` y `ventas_lineas.csv`. "
            "Se validó una muestra alineada para confirmar que no aporta información necesaria para el MMM semanal "
            "y se agregó `ventas_lineas.csv` directamente para evitar explosiones por join."
        ),
        "",
        markdown_table(
            ["métrica", "valor"],
            [
                ["filas comparadas en muestra", pedidos_sample["rows_compared"]],
                ["mismatches", json.dumps(pedidos_sample["mismatch_counts"], ensure_ascii=False)],
                ["muestra alineada", pedidos_sample["sample_alignment_ok"]],
            ],
        ),
        "",
        "## Resumen de fuentes",
        "",
        markdown_table(
            ["fuente", "resumen"],
            [
                ["ventas_lineas", json.dumps(sales_summary, ensure_ascii=False)],
                ["trafico_tienda_web_diario", json.dumps(traffic_summary, ensure_ascii=False)],
                ["calendario_ciudad", json.dumps(calendar_summary, ensure_ascii=False)],
                ["inversion_medios_semanal", json.dumps(media_summary, ensure_ascii=False)],
            ],
        ),
        "",
        "## Nulos",
        "",
        markdown_table(
            ["columna", "nulos", "% nulos", "esperado", "criterio"],
            [
                [
                    row["columna"],
                    row["nulos"],
                    row["porcentaje_nulos"],
                    row["nulo_esperado"],
                    row["criterio"],
                ]
                for row in validation["null_checks"]
                if row["nulos"] > 0
            ],
        ),
        "",
        "## Descriptivos principales",
        "",
        markdown_table(
            ["columna", "count", "min", "mean", "max"],
            [
                [row["columna"], row["count"], row["min"], row["mean"], row["max"]]
                for row in validation["descriptions"]
            ],
        ),
        "",
        "## Conclusión",
        "",
        (
            "El dataset queda listo para fase 3 si el modelado se limita al alcance aceptado: "
            "MMM semanal por ciudad, sin análisis por producto y usando ventas netas sin IVA como variable objetivo."
        ),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    data_dir: Path = DEFAULT_DATA_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    validation_report: Path = DEFAULT_VALIDATION_REPORT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    pedidos_sample_size: int = 100_000,
) -> dict[str, Any]:
    data_dir = data_dir.resolve()
    dataset_path = dataset_path.resolve()
    validation_report = validation_report.resolve()
    output_dir = output_dir.resolve()

    for filename in [
        "pedidos.csv",
        "ventas_lineas.csv",
        "trafico_tienda_web_diario.csv",
        "calendario_ciudad.csv",
        "inversion_medios_semanal.csv",
    ]:
        if not (data_dir / filename).exists():
            raise FileNotFoundError(f"Missing required file: {data_dir / filename}")

    pedidos_sample = sample_validate_pedidos_vs_lineas(data_dir, pedidos_sample_size)
    calendar_weekly, weeks, cities, calendar_summary = read_calendar(data_dir)
    if cities != EXPECTED_CITIES:
        raise ValueError(f"Unexpected city domain in calendar: {cities}")

    traffic_weekly, traffic_summary = aggregate_traffic(data_dir)
    media_weekly, media_columns, media_summary = aggregate_media(data_dir)
    sales_weekly, sales_summary = aggregate_sales(data_dir)

    rows, columns = build_master_rows(
        weeks,
        cities,
        calendar_weekly,
        sales_weekly,
        traffic_weekly,
        media_weekly,
        media_columns,
    )
    validation = validate_master(rows, columns, weeks, cities, sales_summary, media_summary, media_columns)

    if not validation["integrity"]["unique_key_ok"]:
        raise ValueError("Duplicate semana_inicio+ciudad keys found in final dataset.")
    if not validation["integrity"]["coverage_ok"]:
        raise ValueError("Coverage check failed: final dataset is not complete week x city grid.")
    if not validation["integrity"]["sales_totals_ok"]:
        raise ValueError("Sales totals are not conserved after pipeline.")
    if not validation["integrity"]["investment_totals_ok"]:
        raise ValueError("Investment totals are not conserved after pipeline.")

    write_csv(dataset_path, rows, columns)
    write_csv(
        output_dir / "check_totales.csv",
        [
            {
                "metrica": "ventas_netas_sin_iva_eur",
                "origen": validation["totals"]["source_sales_net_eur"],
                "dataset": validation["totals"]["dataset_sales_net_eur"],
                "diferencia": validation["totals"]["sales_difference_eur"],
                "tolerancia": validation["totals"]["tolerance_eur"],
            },
            {
                "metrica": "inversion_medios_eur",
                "origen": validation["totals"]["source_investment_eur"],
                "dataset": validation["totals"]["dataset_investment_eur"],
                "diferencia": validation["totals"]["investment_difference_eur"],
                "tolerancia": validation["totals"]["tolerance_eur"],
            },
        ],
        ["metrica", "origen", "dataset", "diferencia", "tolerancia"],
    )
    write_csv(output_dir / "check_nulos.csv", validation["null_checks"], list(validation["null_checks"][0]))
    write_csv(output_dir / "check_cobertura.csv", [validation["coverage"]], list(validation["coverage"]))
    write_csv(output_dir / "check_descriptivos.csv", validation["descriptions"], list(validation["descriptions"][0]))

    write_validation_report(
        validation_report,
        dataset_path,
        validation,
        sales_summary,
        traffic_summary,
        calendar_summary,
        media_summary,
        pedidos_sample,
    )

    summary = {
        "dataset_path": str(dataset_path),
        "validation_report": str(validation_report),
        "rows": len(rows),
        "columns": len(columns),
        "coverage": validation["coverage"],
        "totals": validation["totals"],
        "integrity": validation["integrity"],
        "media_columns": media_columns,
        "sales_summary": sales_summary,
        "traffic_summary": traffic_summary,
        "calendar_summary": calendar_summary,
        "media_summary": media_summary,
        "pedidos_sample": pedidos_sample,
    }
    (output_dir / "build_master_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build K-MODA weekly city MMM dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pedidos-sample-size", type=int, default=100_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_pipeline(
        data_dir=args.data_dir,
        dataset_path=args.dataset_path,
        validation_report=args.validation_report,
        output_dir=args.output_dir,
        pedidos_sample_size=args.pedidos_sample_size,
    )
    print("Dataset MMM semanal-ciudad generado correctamente.")
    print(f"Dataset: {summary['dataset_path']}")
    print(f"Filas: {summary['rows']} | Columnas: {summary['columns']}")
    print(f"Validación: {summary['validation_report']}")


if __name__ == "__main__":
    main()
