"""Reusable data audit and validation utilities for the K-MODA MMM project.

The module intentionally uses only the Python standard library. That keeps the
phase-1 audit executable before the analytical environment is fully installed.
"""

from __future__ import annotations

import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "out_csv_final (2)"

EXPECTED_FILES = [
    "calendario_ciudad.csv",
    "clientes.csv",
    "inversion_medios_semanal.csv",
    "pedidos.csv",
    "productos.csv",
    "trafico_tienda_web_diario.csv",
    "ventas_lineas.csv",
]

NULL_TOKENS = {"", "na", "n/a", "null", "none", "nan"}
MOJIBAKE_MARKERS = ("Ã", "Â", "�")


FILE_SPECS: dict[str, dict[str, Any]] = {
    "calendario_ciudad.csv": {
        "primary_key": ["fecha", "ciudad"],
        "date_columns": ["fecha"],
        "city_columns": ["ciudad"],
        "cardinality_columns": [
            "ciudad",
            "anio",
            "mes",
            "dia_semana",
            "fin_de_semana",
            "payday_flag",
            "rebajas_flag",
            "black_friday_flag",
            "navidad_flag",
            "semana_santa_flag",
            "vacaciones_escolares_flag",
            "festivo_local_flag",
            "incidencia_ecommerce_flag",
        ],
        "non_negative_columns": ["lluvia_indice", "turismo_indice"],
        "bounded_columns": {
            "lluvia_indice": (0, 100),
            "turismo_indice": (0, 100),
        },
    },
    "clientes.csv": {
        "primary_key": ["id_cliente"],
        "date_columns": ["fecha_alta"],
        "city_columns": ["ciudad_residencia"],
        "cardinality_columns": [
            "ciudad_residencia",
            "sexo",
            "segmento",
            "canal_preferido",
        ],
        "non_negative_columns": [
            "edad",
            "sensibilidad_descuento",
            "propension_omnicanal",
        ],
        "bounded_columns": {"propension_omnicanal": (0, 1)},
    },
    "inversion_medios_semanal.csv": {
        "primary_key": ["semana_inicio", "ciudad", "canal_medio"],
        "date_columns": ["semana_inicio", "semana_fin"],
        "city_columns": ["ciudad"],
        "cardinality_columns": [
            "ciudad",
            "anio",
            "semana_iso",
            "canal_medio",
            "tipo_medio",
            "objetivo_principal",
        ],
        "non_negative_columns": ["inversion_eur"],
    },
    "pedidos.csv": {
        "primary_key": ["id_pedido"],
        "date_columns": ["fecha_pedido"],
        "city_columns": ["ciudad"],
        "cardinality_columns": ["ciudad", "canal_venta"],
        "non_negative_columns": [
            "num_articulos",
            "importe_bruto_con_iva_eur",
            "importe_neto_sin_iva_eur",
            "coste_total_eur",
        ],
    },
    "productos.csv": {
        "primary_key": ["sku"],
        "date_columns": [],
        "city_columns": [],
        "cardinality_columns": [
            "categoria",
            "subcategoria",
            "temporada_fuerte",
            "iva_pct",
        ],
        "non_negative_columns": [
            "pvp_bruto_ref_eur",
            "iva_pct",
            "coste_produccion_eur",
            "margen_objetivo_pct",
        ],
        "bounded_columns": {
            "iva_pct": (0, 1),
            "margen_objetivo_pct": (0, 1),
        },
    },
    "trafico_tienda_web_diario.csv": {
        "primary_key": ["fecha", "ciudad"],
        "date_columns": ["fecha"],
        "city_columns": ["ciudad"],
        "cardinality_columns": [
            "ciudad",
            "rebajas_flag",
            "black_friday_flag",
            "navidad_flag",
            "payday_flag",
            "festivo_local_flag",
            "incidencia_ecommerce_flag",
        ],
        "non_negative_columns": [
            "visitas_tienda",
            "pedidos_tienda",
            "pedidos_click_collect",
            "tasa_conversion_tienda_pct",
            "sesiones_web",
            "pedidos_online",
            "tasa_conversion_web_pct",
            "lluvia_indice",
            "turismo_indice",
        ],
        "bounded_columns": {
            "tasa_conversion_tienda_pct": (0, 1),
            "tasa_conversion_web_pct": (0, 1),
            "lluvia_indice": (0, 100),
            "turismo_indice": (0, 100),
        },
    },
    "ventas_lineas.csv": {
        "primary_key": ["id_linea"],
        "date_columns": ["fecha_venta"],
        "city_columns": ["ciudad"],
        "cardinality_columns": [
            "ciudad",
            "canal_venta",
            "sku",
            "categoria",
            "subcategoria",
            "descuento_pct",
        ],
        "non_negative_columns": [
            "pvp_bruto_eur",
            "descuento_pct",
            "venta_neta_sin_iva_eur",
            "coste_produccion_eur",
            "cantidad_unidades",
        ],
        "bounded_columns": {"descuento_pct": (0, 100)},
    },
}


def csv_path(data_dir: Path, filename: str) -> Path:
    return data_dir / filename


def open_csv(path: Path):
    return path.open("r", encoding="utf-8-sig", errors="replace", newline="")


def clean_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def is_null(value: Any) -> bool:
    return clean_value(value).lower() in NULL_TOKENS


def parse_float(value: Any) -> float | None:
    text = clean_value(value)
    if is_null(text):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_int(value: Any) -> int | None:
    text = clean_value(value)
    if is_null(text):
        return None
    if not re.fullmatch(r"[-+]?\d+", text):
        return None
    try:
        return int(text)
    except ValueError:
        return None


def parse_date(value: Any) -> date | None:
    text = clean_value(value)
    if is_null(text):
        return None
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def date_to_str(value: date | None) -> str:
    return value.isoformat() if value else ""


def safe_float(value: Any, default: float = 0.0) -> float:
    parsed = parse_float(value)
    return default if parsed is None else parsed


def get_header(path: Path) -> list[str]:
    with open_csv(path) as handle:
        reader = csv.reader(handle)
        return next(reader)


def row_key(row: dict[str, str], columns: list[str]) -> tuple[str, ...]:
    return tuple(clean_value(row.get(column, "")) for column in columns)


def make_issue(
    check: str,
    severity: str,
    count: int | float,
    detail: str,
    samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "check": check,
        "severity": severity,
        "count": count,
        "detail": detail,
        "samples": samples or [],
    }


def add_sample(samples: list[dict[str, Any]], sample: dict[str, Any], limit: int = 5) -> None:
    if len(samples) < limit:
        samples.append(sample)


def infer_type(type_stats: dict[str, int], column: str) -> str:
    non_null = type_stats["non_null"]
    if non_null == 0:
        return "empty"
    if type_stats["date_like"] == non_null:
        return "date"
    if type_stats["bool_like"] == non_null and (
        column.endswith("_flag") or column.startswith("flag_")
    ):
        return "boolean"
    if type_stats["int_like"] == non_null:
        return "integer"
    if type_stats["float_like"] == non_null:
        return "float"
    return "string"


def profile_csv(path: Path, spec: dict[str, Any] | None = None, sample_size: int = 5) -> dict[str, Any]:
    """Profile one CSV with exact row counts, nulls, key duplicates and ranges."""

    spec = spec or {}
    primary_key = spec.get("primary_key", [])
    date_columns = set(spec.get("date_columns", []))
    city_columns = set(spec.get("city_columns", []))
    cardinality_columns = set(spec.get("cardinality_columns", []))
    non_negative_columns = set(spec.get("non_negative_columns", []))
    bounded_columns: dict[str, tuple[float, float]] = spec.get("bounded_columns", {})

    with open_csv(path) as handle:
        reader = csv.reader(handle)
        header = next(reader)

        null_counts = Counter()
        non_null_counts = Counter()
        type_stats = {
            column: Counter(
                {
                    "non_null": 0,
                    "int_like": 0,
                    "float_like": 0,
                    "date_like": 0,
                    "bool_like": 0,
                }
            )
            for column in header
        }
        date_ranges = {
            column: {"min": None, "max": None, "parse_failures": 0}
            for column in date_columns
            if column in header
        }
        numeric_ranges = {
            column: {
                "min": None,
                "max": None,
                "parse_failures": 0,
                "negative_count": 0,
            }
            for column in set(non_negative_columns).union(bounded_columns)
            if column in header
        }
        bounded_outliers = Counter()
        bounded_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        city_values = {column: set() for column in city_columns if column in header}
        cardinalities = {column: set() for column in cardinality_columns if column in header}
        mojibake_counts = Counter()
        mojibake_samples: dict[str, list[str]] = defaultdict(list)
        key_seen: set[Any] = set()
        key_duplicate_count = 0
        key_null_count = 0
        duplicate_samples: list[dict[str, Any]] = []
        malformed_rows = 0
        malformed_samples: list[dict[str, Any]] = []
        samples: list[dict[str, str]] = []
        row_count = 0

        for raw_row in reader:
            row_count += 1
            if len(raw_row) != len(header):
                malformed_rows += 1
                add_sample(
                    malformed_samples,
                    {"row_number": row_count + 1, "field_count": len(raw_row)},
                )
                if len(raw_row) < len(header):
                    raw_row = raw_row + [""] * (len(header) - len(raw_row))
                else:
                    raw_row = raw_row[: len(header)]

            row = dict(zip(header, raw_row))
            if len(samples) < sample_size:
                samples.append(row.copy())

            if primary_key:
                key = row_key(row, primary_key)
                if any(is_null(part) for part in key):
                    key_null_count += 1
                elif key in key_seen:
                    key_duplicate_count += 1
                    add_sample(duplicate_samples, {"row_number": row_count + 1, "key": key})
                else:
                    key_seen.add(key)

            for column in header:
                value = clean_value(row.get(column, ""))
                if is_null(value):
                    null_counts[column] += 1
                    continue

                non_null_counts[column] += 1
                stats = type_stats[column]
                stats["non_null"] += 1
                if parse_int(value) is not None:
                    stats["int_like"] += 1
                if parse_float(value) is not None:
                    stats["float_like"] += 1
                if parse_date(value) is not None:
                    stats["date_like"] += 1
                if value.lower() in {"0", "1", "true", "false", "si", "no", "sí"}:
                    stats["bool_like"] += 1

                if any(marker in value for marker in MOJIBAKE_MARKERS):
                    mojibake_counts[column] += 1
                    if len(mojibake_samples[column]) < 5:
                        mojibake_samples[column].append(value)

            for column in cardinalities:
                cardinalities[column].add(clean_value(row.get(column, "")))

            for column in city_values:
                if not is_null(row.get(column, "")):
                    city_values[column].add(clean_value(row.get(column, "")))

            for column in date_ranges:
                value = row.get(column, "")
                if is_null(value):
                    continue
                parsed = parse_date(value)
                if parsed is None:
                    date_ranges[column]["parse_failures"] += 1
                    continue
                current_min = date_ranges[column]["min"]
                current_max = date_ranges[column]["max"]
                date_ranges[column]["min"] = parsed if current_min is None else min(current_min, parsed)
                date_ranges[column]["max"] = parsed if current_max is None else max(current_max, parsed)

            for column in numeric_ranges:
                value = row.get(column, "")
                if is_null(value):
                    continue
                parsed = parse_float(value)
                if parsed is None or math.isnan(parsed):
                    numeric_ranges[column]["parse_failures"] += 1
                    continue
                current_min = numeric_ranges[column]["min"]
                current_max = numeric_ranges[column]["max"]
                numeric_ranges[column]["min"] = (
                    parsed if current_min is None else min(current_min, parsed)
                )
                numeric_ranges[column]["max"] = (
                    parsed if current_max is None else max(current_max, parsed)
                )
                if column in non_negative_columns and parsed < 0:
                    numeric_ranges[column]["negative_count"] += 1
                if column in bounded_columns:
                    lower, upper = bounded_columns[column]
                    if parsed < lower or parsed > upper:
                        bounded_outliers[column] += 1
                        add_sample(
                            bounded_samples[column],
                            {"row_number": row_count + 1, "value": parsed},
                        )

    full_row_duplicate_count = 0
    if primary_key and key_duplicate_count == 0 and key_null_count == 0:
        full_row_duplicate_note = "0 inferred because candidate primary key is unique and non-null"
    else:
        full_row_duplicate_note = (
            "not computed separately; inspect candidate key duplicates and malformed rows"
        )
        full_row_duplicate_count = key_duplicate_count

    null_percentages = {
        column: (null_counts[column] / row_count * 100 if row_count else 0.0)
        for column in header
    }

    inferred_types = {
        column: infer_type(type_stats[column], column)
        for column in header
    }

    date_ranges_serialized = {
        column: {
            "min": date_to_str(values["min"]),
            "max": date_to_str(values["max"]),
            "parse_failures": values["parse_failures"],
        }
        for column, values in date_ranges.items()
    }
    numeric_ranges_serialized = {
        column: values.copy()
        for column, values in numeric_ranges.items()
    }

    anomalies: list[dict[str, Any]] = []
    if malformed_rows:
        anomalies.append(
            make_issue(
                f"{path.name}: malformed_rows",
                "critical",
                malformed_rows,
                "Rows with a different number of fields than the header.",
                malformed_samples,
            )
        )
    if key_null_count:
        anomalies.append(
            make_issue(
                f"{path.name}: primary_key_nulls",
                "critical",
                key_null_count,
                f"Null values in candidate primary key {primary_key}.",
            )
        )
    if key_duplicate_count:
        anomalies.append(
            make_issue(
                f"{path.name}: primary_key_duplicates",
                "critical",
                key_duplicate_count,
                f"Duplicate values in candidate primary key {primary_key}.",
                duplicate_samples,
            )
        )

    for column, values in numeric_ranges.items():
        if values["parse_failures"]:
            anomalies.append(
                make_issue(
                    f"{path.name}: numeric_parse_failures:{column}",
                    "warning",
                    values["parse_failures"],
                    f"Non-null values in {column} that cannot be parsed as numeric.",
                )
            )
        if values["negative_count"]:
            anomalies.append(
                make_issue(
                    f"{path.name}: negative_values:{column}",
                    "warning",
                    values["negative_count"],
                    f"Negative values found in non-negative business metric {column}.",
                )
            )

    for column, count in bounded_outliers.items():
        lower, upper = bounded_columns[column]
        anomalies.append(
            make_issue(
                f"{path.name}: out_of_range:{column}",
                "warning",
                count,
                f"Values outside expected range [{lower}, {upper}] in {column}.",
                bounded_samples[column],
            )
        )

    for column, values in date_ranges.items():
        if values["parse_failures"]:
            anomalies.append(
                make_issue(
                    f"{path.name}: date_parse_failures:{column}",
                    "critical",
                    values["parse_failures"],
                    f"Non-null values in {column} that cannot be parsed as YYYY-MM-DD.",
                )
            )

    for column, count in mojibake_counts.items():
        anomalies.append(
            make_issue(
                f"{path.name}: possible_encoding_artifact:{column}",
                "warning",
                count,
                f"Values containing common mojibake markers in {column}.",
                [{"value": value} for value in mojibake_samples[column]],
            )
        )

    return {
        "file": path.name,
        "path": str(path),
        "row_count": row_count,
        "column_count": len(header),
        "columns": header,
        "inferred_types": inferred_types,
        "null_counts": dict(null_counts),
        "null_percentages": null_percentages,
        "primary_key": primary_key,
        "primary_key_unique_count": len(key_seen) if primary_key else None,
        "primary_key_duplicate_count": key_duplicate_count if primary_key else None,
        "primary_key_null_count": key_null_count if primary_key else None,
        "full_row_duplicate_count": full_row_duplicate_count,
        "full_row_duplicate_note": full_row_duplicate_note,
        "samples": samples,
        "date_ranges": date_ranges_serialized,
        "numeric_ranges": numeric_ranges_serialized,
        "cardinalities": {
            column: {
                "unique_count": len(values),
                "values_sample": sorted(values)[:30],
            }
            for column, values in cardinalities.items()
        },
        "city_values": {
            column: sorted(values)
            for column, values in city_values.items()
        },
        "anomalies": anomalies,
    }


def profile_all(data_dir: Path) -> list[dict[str, Any]]:
    missing = [filename for filename in EXPECTED_FILES if not csv_path(data_dir, filename).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected CSV files: {missing}")
    return [
        profile_csv(csv_path(data_dir, filename), FILE_SPECS.get(filename, {}))
        for filename in EXPECTED_FILES
    ]


def load_key_set(
    path: Path,
    key_columns: list[str],
) -> tuple[set[tuple[str, ...]], int, int, set[str], dict[str, tuple[date | None, date | None]]]:
    seen: set[tuple[str, ...]] = set()
    duplicate_count = 0
    null_key_count = 0
    cities: set[str] = set()
    date_ranges: dict[str, tuple[date | None, date | None]] = {}
    spec = FILE_SPECS.get(path.name, {})
    city_columns = set(spec.get("city_columns", []))
    date_columns = set(spec.get("date_columns", []))

    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = row_key(row, key_columns)
            if any(is_null(part) for part in key):
                null_key_count += 1
            elif key in seen:
                duplicate_count += 1
            else:
                seen.add(key)

            for column in city_columns:
                value = clean_value(row.get(column, ""))
                if value:
                    cities.add(value)

            for column in date_columns:
                parsed = parse_date(row.get(column, ""))
                if parsed is None:
                    continue
                current_min, current_max = date_ranges.get(column, (None, None))
                date_ranges[column] = (
                    parsed if current_min is None else min(current_min, parsed),
                    parsed if current_max is None else max(current_max, parsed),
                )

    return seen, duplicate_count, null_key_count, cities, date_ranges


def load_single_column_set(path: Path, column: str) -> tuple[set[str], int, int]:
    values: set[str] = set()
    duplicate_count = 0
    null_count = 0
    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = clean_value(row.get(column, ""))
            if is_null(value):
                null_count += 1
            elif value in values:
                duplicate_count += 1
            else:
                values.add(value)
    return values, duplicate_count, null_count


def scan_transaction_table(
    path: Path,
    date_column: str,
    client_ids: set[str],
    calendar_keys: set[tuple[str, ...]],
    traffic_keys: set[tuple[str, ...]],
    product_skus: set[str] | None = None,
) -> dict[str, Any]:
    city_counts = Counter()
    canal_counts = Counter()
    distinct_clients: set[str] = set()
    orphan_client_count = 0
    orphan_client_samples: list[dict[str, Any]] = []
    calendar_missing_count = 0
    calendar_missing_samples: list[dict[str, Any]] = []
    traffic_missing_count = 0
    traffic_missing_samples: list[dict[str, Any]] = []
    orphan_sku_count = 0
    orphan_sku_samples: list[dict[str, Any]] = []
    sku_counts = Counter()
    date_min: date | None = None
    date_max: date | None = None
    row_count = 0

    with open_csv(path) as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row_count += 1
            city = clean_value(row.get("ciudad", ""))
            city_counts[city] += 1
            canal = clean_value(row.get("canal_venta", ""))
            if canal:
                canal_counts[canal] += 1

            parsed_date = parse_date(row.get(date_column, ""))
            if parsed_date:
                date_min = parsed_date if date_min is None else min(date_min, parsed_date)
                date_max = parsed_date if date_max is None else max(date_max, parsed_date)
            date_text = clean_value(row.get(date_column, ""))
            relation_key = (date_text, city)

            client = clean_value(row.get("id_cliente", ""))
            if client:
                distinct_clients.add(client)
                if client not in client_ids:
                    orphan_client_count += 1
                    add_sample(
                        orphan_client_samples,
                        {
                            "row": row_count + 1,
                            "id_cliente": client,
                            "fecha": date_text,
                            "ciudad": city,
                        },
                    )

            if relation_key not in calendar_keys:
                calendar_missing_count += 1
                add_sample(
                    calendar_missing_samples,
                    {"row": row_count + 1, "fecha": date_text, "ciudad": city},
                )

            if relation_key not in traffic_keys:
                traffic_missing_count += 1
                add_sample(
                    traffic_missing_samples,
                    {"row": row_count + 1, "fecha": date_text, "ciudad": city},
                )

            if product_skus is not None:
                sku = clean_value(row.get("sku", ""))
                sku_counts[sku] += 1
                if sku and sku not in product_skus:
                    orphan_sku_count += 1
                    add_sample(
                        orphan_sku_samples,
                        {
                            "row": row_count + 1,
                            "sku": sku,
                            "id_pedido": row.get("id_pedido", ""),
                        },
                    )

    return {
        "rows": row_count,
        "city_counts": dict(city_counts),
        "canal_counts": dict(canal_counts),
        "distinct_clients_count": len(distinct_clients),
        "orphan_client_count": orphan_client_count,
        "orphan_client_samples": orphan_client_samples,
        "calendar_missing_count": calendar_missing_count,
        "calendar_missing_samples": calendar_missing_samples,
        "traffic_missing_count": traffic_missing_count,
        "traffic_missing_samples": traffic_missing_samples,
        "orphan_sku_count": orphan_sku_count,
        "orphan_sku_samples": orphan_sku_samples,
        "sku_counts": dict(sku_counts),
        "date_min": date_to_str(date_min),
        "date_max": date_to_str(date_max),
    }


def compare_pedidos_ventas_lineas(data_dir: Path) -> dict[str, Any]:
    pedidos_path = csv_path(data_dir, "pedidos.csv")
    lineas_path = csv_path(data_dir, "ventas_lineas.csv")
    result: dict[str, Any] = {
        "mode": "positional_one_to_one",
        "rows_compared": 0,
        "id_mismatches": 0,
        "field_mismatches": Counter(),
        "numeric_mismatches": Counter(),
        "samples": [],
        "pedidos_extra_rows": 0,
        "lineas_extra_rows": 0,
    }

    with open_csv(pedidos_path) as pedidos_handle, open_csv(lineas_path) as lineas_handle:
        pedidos_reader = csv.DictReader(pedidos_handle)
        lineas_reader = csv.DictReader(lineas_handle)

        while True:
            pedido = next(pedidos_reader, None)
            linea = next(lineas_reader, None)
            if pedido is None and linea is None:
                break
            if pedido is None:
                result["lineas_extra_rows"] += 1
                continue
            if linea is None:
                result["pedidos_extra_rows"] += 1
                continue

            result["rows_compared"] += 1
            row_number = result["rows_compared"] + 1
            pedido_id = clean_value(pedido.get("id_pedido", ""))
            linea_pedido_id = clean_value(linea.get("id_pedido", ""))

            if pedido_id != linea_pedido_id:
                result["id_mismatches"] += 1
                add_sample(
                    result["samples"],
                    {
                        "row": row_number,
                        "pedido_id": pedido_id,
                        "linea_id_pedido": linea_pedido_id,
                        "type": "id_pedido mismatch",
                    },
                )
                continue

            field_pairs = {
                "fecha": ("fecha_pedido", "fecha_venta"),
                "id_cliente": ("id_cliente", "id_cliente"),
                "ciudad": ("ciudad", "ciudad"),
                "canal_venta": ("canal_venta", "canal_venta"),
            }
            for label, (pedido_column, linea_column) in field_pairs.items():
                if clean_value(pedido.get(pedido_column, "")) != clean_value(linea.get(linea_column, "")):
                    result["field_mismatches"][label] += 1
                    add_sample(
                        result["samples"],
                        {
                            "row": row_number,
                            "id_pedido": pedido_id,
                            "type": f"{label} mismatch",
                            "pedido": pedido.get(pedido_column, ""),
                            "linea": linea.get(linea_column, ""),
                        },
                    )

            numeric_pairs = {
                "num_articulos_vs_cantidad_unidades": ("num_articulos", "cantidad_unidades"),
                "importe_bruto_vs_pvp_bruto": ("importe_bruto_con_iva_eur", "pvp_bruto_eur"),
                "importe_neto_vs_venta_neta": (
                    "importe_neto_sin_iva_eur",
                    "venta_neta_sin_iva_eur",
                ),
                "coste_total_vs_coste_linea": ("coste_total_eur", "coste_produccion_eur"),
            }
            for label, (pedido_column, linea_column) in numeric_pairs.items():
                pedido_value = safe_float(pedido.get(pedido_column, ""))
                linea_value = safe_float(linea.get(linea_column, ""))
                if abs(pedido_value - linea_value) > 0.01:
                    result["numeric_mismatches"][label] += 1
                    add_sample(
                        result["samples"],
                        {
                            "row": row_number,
                            "id_pedido": pedido_id,
                            "type": f"{label} mismatch",
                            "pedido": pedido_value,
                            "linea": linea_value,
                        },
                    )

    result["field_mismatches"] = dict(result["field_mismatches"])
    result["numeric_mismatches"] = dict(result["numeric_mismatches"])
    result["one_to_one_confirmed"] = (
        result["id_mismatches"] == 0
        and result["pedidos_extra_rows"] == 0
        and result["lineas_extra_rows"] == 0
    )
    return result


def validate_relations(data_dir: Path) -> dict[str, Any]:
    """Validate logical primary and foreign keys across the seven CSV files."""

    issues: list[dict[str, Any]] = []

    clientes_path = csv_path(data_dir, "clientes.csv")
    productos_path = csv_path(data_dir, "productos.csv")
    calendario_path = csv_path(data_dir, "calendario_ciudad.csv")
    trafico_path = csv_path(data_dir, "trafico_tienda_web_diario.csv")
    inversion_path = csv_path(data_dir, "inversion_medios_semanal.csv")
    pedidos_path = csv_path(data_dir, "pedidos.csv")
    lineas_path = csv_path(data_dir, "ventas_lineas.csv")

    client_ids, client_dups, client_nulls = load_single_column_set(clientes_path, "id_cliente")
    product_skus, product_dups, product_nulls = load_single_column_set(productos_path, "sku")
    calendar_keys, calendar_dups, calendar_nulls, calendar_cities, calendar_dates = load_key_set(
        calendario_path, ["fecha", "ciudad"]
    )
    traffic_keys, traffic_dups, traffic_nulls, traffic_cities, traffic_dates = load_key_set(
        trafico_path, ["fecha", "ciudad"]
    )
    media_keys, media_dups, media_nulls, media_cities, media_dates = load_key_set(
        inversion_path, ["semana_inicio", "ciudad", "canal_medio"]
    )

    if client_dups or client_nulls:
        issues.append(
            make_issue(
                "clientes primary key",
                "critical",
                client_dups + client_nulls,
                "id_cliente should be unique and non-null.",
            )
        )
    if product_dups or product_nulls:
        issues.append(
            make_issue(
                "productos primary key",
                "critical",
                product_dups + product_nulls,
                "sku should be unique and non-null.",
            )
        )
    for name, dups, nulls, detail in [
        ("calendario_ciudad date-city key", calendar_dups, calendar_nulls, "fecha+ciudad"),
        ("trafico_tienda_web_diario date-city key", traffic_dups, traffic_nulls, "fecha+ciudad"),
        (
            "inversion_medios_semanal week-city-channel key",
            media_dups,
            media_nulls,
            "semana_inicio+ciudad+canal_medio",
        ),
    ]:
        if dups or nulls:
            issues.append(
                make_issue(
                    name,
                    "critical",
                    dups + nulls,
                    f"Candidate key {detail} has duplicates or nulls.",
                )
            )

    pedidos_scan = scan_transaction_table(
        pedidos_path,
        "fecha_pedido",
        client_ids,
        calendar_keys,
        traffic_keys,
    )
    lineas_scan = scan_transaction_table(
        lineas_path,
        "fecha_venta",
        client_ids,
        calendar_keys,
        traffic_keys,
        product_skus=product_skus,
    )
    pedidos_lineas = compare_pedidos_ventas_lineas(data_dir)

    if pedidos_scan["orphan_client_count"]:
        issues.append(
            make_issue(
                "pedidos -> clientes",
                "critical",
                pedidos_scan["orphan_client_count"],
                "Pedidos with id_cliente not found in clientes.csv.",
                pedidos_scan["orphan_client_samples"],
            )
        )
    if lineas_scan["orphan_client_count"]:
        issues.append(
            make_issue(
                "ventas_lineas -> clientes",
                "critical",
                lineas_scan["orphan_client_count"],
                "Line items with id_cliente not found in clientes.csv.",
                lineas_scan["orphan_client_samples"],
            )
        )
    if lineas_scan["orphan_sku_count"]:
        issues.append(
            make_issue(
                "ventas_lineas -> productos",
                "critical",
                lineas_scan["orphan_sku_count"],
                "Line items with sku not found in productos.csv.",
                lineas_scan["orphan_sku_samples"],
            )
        )
    if pedidos_scan["calendar_missing_count"]:
        issues.append(
            make_issue(
                "pedidos -> calendario_ciudad",
                "critical",
                pedidos_scan["calendar_missing_count"],
                "Pedidos whose fecha_pedido+ciudad is missing in calendario_ciudad.",
                pedidos_scan["calendar_missing_samples"],
            )
        )
    if lineas_scan["calendar_missing_count"]:
        issues.append(
            make_issue(
                "ventas_lineas -> calendario_ciudad",
                "critical",
                lineas_scan["calendar_missing_count"],
                "Line items whose fecha_venta+ciudad is missing in calendario_ciudad.",
                lineas_scan["calendar_missing_samples"],
            )
        )
    if pedidos_scan["traffic_missing_count"]:
        issues.append(
            make_issue(
                "pedidos -> trafico_tienda_web_diario",
                "warning",
                pedidos_scan["traffic_missing_count"],
                "Pedidos whose fecha_pedido+ciudad is missing in trafico_tienda_web_diario.",
                pedidos_scan["traffic_missing_samples"],
            )
        )
    if lineas_scan["traffic_missing_count"]:
        issues.append(
            make_issue(
                "ventas_lineas -> trafico_tienda_web_diario",
                "warning",
                lineas_scan["traffic_missing_count"],
                "Line items whose fecha_venta+ciudad is missing in trafico_tienda_web_diario.",
                lineas_scan["traffic_missing_samples"],
            )
        )

    if not pedidos_lineas["one_to_one_confirmed"]:
        issues.append(
            make_issue(
                "pedidos -> ventas_lineas",
                "critical",
                pedidos_lineas["id_mismatches"]
                + pedidos_lineas["pedidos_extra_rows"]
                + pedidos_lineas["lineas_extra_rows"],
                "pedidos.csv and ventas_lineas.csv are not aligned as one row per order.",
                pedidos_lineas["samples"],
            )
        )

    for mismatch_type, count in pedidos_lineas["field_mismatches"].items():
        issues.append(
            make_issue(
                f"pedidos vs ventas_lineas field mismatch: {mismatch_type}",
                "critical",
                count,
                f"The field {mismatch_type} differs between pedidos and ventas_lineas.",
                pedidos_lineas["samples"],
            )
        )
    for mismatch_type, count in pedidos_lineas["numeric_mismatches"].items():
        issues.append(
            make_issue(
                f"pedidos vs ventas_lineas numeric mismatch: {mismatch_type}",
                "critical",
                count,
                f"The metric {mismatch_type} differs between pedidos and ventas_lineas.",
                pedidos_lineas["samples"],
            )
        )

    city_inventory = [
        {
            "table": "calendario_ciudad",
            "column": "ciudad",
            "city_count": len(calendar_cities),
            "cities": sorted(calendar_cities),
        },
        {
            "table": "trafico_tienda_web_diario",
            "column": "ciudad",
            "city_count": len(traffic_cities),
            "cities": sorted(traffic_cities),
        },
        {
            "table": "inversion_medios_semanal",
            "column": "ciudad",
            "city_count": len(media_cities),
            "cities": sorted(media_cities),
        },
        {
            "table": "pedidos",
            "column": "ciudad",
            "city_count": len(pedidos_scan["city_counts"]),
            "cities": sorted(pedidos_scan["city_counts"]),
        },
        {
            "table": "ventas_lineas",
            "column": "ciudad",
            "city_count": len(lineas_scan["city_counts"]),
            "cities": sorted(lineas_scan["city_counts"]),
        },
    ]

    city_sets = {item["table"]: set(item["cities"]) for item in city_inventory}
    reference_cities = city_sets["calendario_ciudad"]
    for table, cities in city_sets.items():
        if cities != reference_cities:
            issues.append(
                make_issue(
                    f"{table} city domain",
                    "critical",
                    len(reference_cities.symmetric_difference(cities)),
                    "City domain differs from calendario_ciudad.",
                    [
                        {
                            "missing_vs_calendar": sorted(reference_cities - cities),
                            "extra_vs_calendar": sorted(cities - reference_cities),
                        }
                    ],
                )
            )

    all_operational_city_sets_match = all(cities == reference_cities for cities in city_sets.values())
    is_ten_city_case = all_operational_city_sets_match and len(reference_cities) == 10

    return {
        "issues": issues,
        "city_inventory": city_inventory,
        "is_ten_city_case": is_ten_city_case,
        "reference_cities": sorted(reference_cities),
        "dimension_counts": {
            "clientes": len(client_ids),
            "productos": len(product_skus),
            "calendario_date_city_keys": len(calendar_keys),
            "trafico_date_city_keys": len(traffic_keys),
            "media_week_city_channel_keys": len(media_keys),
        },
        "date_ranges": {
            "calendario": {
                key: [date_to_str(values[0]), date_to_str(values[1])]
                for key, values in calendar_dates.items()
            },
            "trafico": {
                key: [date_to_str(values[0]), date_to_str(values[1])]
                for key, values in traffic_dates.items()
            },
            "inversion": {
                key: [date_to_str(values[0]), date_to_str(values[1])]
                for key, values in media_dates.items()
            },
            "pedidos": {
                "fecha_pedido": [pedidos_scan["date_min"], pedidos_scan["date_max"]],
            },
            "ventas_lineas": {
                "fecha_venta": [lineas_scan["date_min"], lineas_scan["date_max"]],
            },
        },
        "pedidos_scan": pedidos_scan,
        "ventas_lineas_scan": lineas_scan,
        "pedidos_ventas_lineas": pedidos_lineas,
    }


def write_csv_rows(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_text = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_text).strip("_").lower()
    return ascii_text or "unknown"
