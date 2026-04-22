"""Run the phase-1 audit for the K-MODA MMM data foundation."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from data_validation import (
    DEFAULT_DATA_DIR,
    EXPECTED_FILES,
    FILE_SPECS,
    json_dumps,
    profile_all,
    validate_relations,
    write_csv_rows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "auditoria_inicial.md"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "audit"


def md_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_Sin registros._"
    output = [
        "| " + " | ".join(md_escape(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        output.append("| " + " | ".join(md_escape(value) for value in row) + " |")
    return "\n".join(output)


def top_issues(issues: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    return sorted(
        [issue for issue in issues if issue.get("count", 0)],
        key=lambda item: (item.get("severity") != "critical", -float(item.get("count", 0))),
    )[:limit]


def summarize_profile(profile: dict[str, Any]) -> list[Any]:
    date_summary = []
    for column, values in profile["date_ranges"].items():
        date_summary.append(f"{column}: {values['min']} a {values['max']}")
    city_summary = []
    for column, values in profile["city_values"].items():
        city_summary.append(f"{column}: {len(values)}")
    return [
        profile["file"],
        f"{profile['row_count']:,}".replace(",", "."),
        profile["column_count"],
        ", ".join(profile["primary_key"]),
        profile["primary_key_duplicate_count"],
        profile["primary_key_null_count"],
        "; ".join(date_summary) if date_summary else "",
        "; ".join(city_summary) if city_summary else "",
    ]


def build_markdown_report(
    profiles: list[dict[str, Any]],
    validation: dict[str, Any],
    source_dir: Path,
    output_dir: Path,
) -> str:
    issues = validation["issues"] + [issue for profile in profiles for issue in profile["anomalies"]]
    issue_counts = Counter(issue["severity"] for issue in issues if issue.get("count", 0))
    critical_count = issue_counts.get("critical", 0)
    warning_count = issue_counts.get("warning", 0)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    reference_cities = validation["reference_cities"]
    is_ten_city_case = validation["is_ten_city_case"]
    readiness = "NO lista plenamente para fase 2" if critical_count else "lista para fase 2 con cautelas"

    lines: list[str] = []
    lines.append("# Auditoría inicial de datos - K-MODA MMM")
    lines.append("")
    lines.append(f"Generado: {generated_at}")
    lines.append(f"Fuente única auditada: `{source_dir}`")
    lines.append("")
    lines.append("## 1. Resumen ejecutivo")
    lines.append("")
    lines.append(
        f"Se auditaron los 7 CSV requeridos y se encontraron {critical_count} grupos de incidencias críticas "
        f"y {warning_count} grupos de advertencias. Estado recomendado: **{readiness}**."
    )
    lines.append("")
    lines.append(
        f"La base operativa trabaja sobre {len(reference_cities)} ciudades: "
        f"{', '.join(reference_cities)}."
    )
    lines.append(
        "El requisito de 10 ciudades queda **confirmado**."
        if is_ten_city_case
        else "El requisito de 10 ciudades **no queda confirmado** en todas las tablas operativas."
    )
    lines.append("")
    if top_issues(issues):
        lines.append("Incidencias principales:")
        for issue in top_issues(issues):
            lines.append(
                f"- **{issue['severity']}** | {issue['check']} | "
                f"{issue['count']:,} casos | {issue['detail']}".replace(",", ".")
            )
    else:
        lines.append("No se detectaron incidencias críticas ni advertencias en las reglas auditadas.")
    lines.append("")

    lines.append("## 2. Inventario y perfilado de archivos")
    lines.append("")
    profile_rows = [summarize_profile(profile) for profile in profiles]
    lines.append(
        md_table(
            [
                "archivo",
                "filas",
                "columnas",
                "clave candidata",
                "duplicados clave",
                "nulos clave",
                "rango temporal",
                "ciudades",
            ],
            profile_rows,
        )
    )
    lines.append("")

    for profile in profiles:
        lines.append(f"### {profile['file']}")
        lines.append("")
        lines.append("Columnas:")
        lines.append(", ".join(f"`{column}`" for column in profile["columns"]))
        lines.append("")
        type_rows = [
            [
                column,
                profile["inferred_types"][column],
                f"{profile['null_percentages'][column]:.4f}%",
            ]
            for column in profile["columns"]
        ]
        lines.append(md_table(["columna", "tipo inferido", "% nulos"], type_rows))
        lines.append("")

        if profile["cardinalities"]:
            card_rows = [
                [
                    column,
                    values["unique_count"],
                    ", ".join(str(value) for value in values["values_sample"][:12]),
                ]
                for column, values in profile["cardinalities"].items()
            ]
            lines.append("Cardinalidades relevantes:")
            lines.append(md_table(["columna", "cardinalidad", "valores de ejemplo"], card_rows))
            lines.append("")

        if profile["numeric_ranges"]:
            numeric_rows = [
                [
                    column,
                    values["min"],
                    values["max"],
                    values["negative_count"],
                    values["parse_failures"],
                ]
                for column, values in profile["numeric_ranges"].items()
            ]
            lines.append("Rangos numéricos y señales de anomalía:")
            lines.append(
                md_table(
                    ["columna", "mínimo", "máximo", "negativos", "fallos parseo"],
                    numeric_rows,
                )
            )
            lines.append("")

        lines.append("Ejemplo de registros:")
        sample_rows = [
            [index + 1, json_dumps(row)]
            for index, row in enumerate(profile["samples"][:3])
        ]
        lines.append(md_table(["#", "registro"], sample_rows))
        lines.append("")

    lines.append("## 3. Validación relacional")
    lines.append("")
    city_rows = [
        [
            item["table"],
            item["column"],
            item["city_count"],
            ", ".join(item["cities"]),
        ]
        for item in validation["city_inventory"]
    ]
    lines.append("Dominio de ciudades por tabla:")
    lines.append(md_table(["tabla", "columna", "n ciudades", "ciudades"], city_rows))
    lines.append("")

    relation_rows = [
        [
            issue["severity"],
            issue["check"],
            f"{issue['count']:,}".replace(",", "."),
            issue["detail"],
            json_dumps(issue.get("samples", [])[:3]),
        ]
        for issue in validation["issues"]
        if issue.get("count", 0)
    ]
    lines.append("Incidencias relacionales:")
    lines.append(
        md_table(
            ["severidad", "validación", "casos", "detalle", "muestras"],
            relation_rows,
        )
    )
    lines.append("")

    alignment = validation["pedidos_ventas_lineas"]
    lines.append("Coherencia pedidos ↔ ventas_lineas:")
    lines.append(
        md_table(
            ["métrica", "valor"],
            [
                ["modo", alignment["mode"]],
                ["filas comparadas", f"{alignment['rows_compared']:,}".replace(",", ".")],
                ["one-to-one confirmado", alignment["one_to_one_confirmed"]],
                ["id_pedido desalineados", alignment["id_mismatches"]],
                ["filas extra en pedidos", alignment["pedidos_extra_rows"]],
                ["filas extra en ventas_lineas", alignment["lineas_extra_rows"]],
                ["mismatches campos", json_dumps(alignment["field_mismatches"])],
                ["mismatches importes", json_dumps(alignment["numeric_mismatches"])],
            ],
        )
    )
    lines.append("")

    lines.append("## 4. Revisión de lógica de negocio")
    lines.append("")
    lines.append(
        "La variable dependiente monetaria recomendada para el rollup transaccional es "
        "`venta_neta_sin_iva_eur` desde `ventas_lineas.csv`, agregada por `fecha_venta` y `ciudad`. "
        "La columna equivalente `importe_neto_sin_iva_eur` en `pedidos.csv` debe usarse como control de reconciliación."
    )
    lines.append("")
    lines.append(
        "Motivo: el neto sin IVA evita mezclar presión comercial con impuestos y es la métrica más limpia para "
        "explicar ventas atribuibles a medios. `importe_bruto_con_iva_eur`/`pvp_bruto_eur` sirven para revisar "
        "descuentos; `coste_total_eur`/`coste_produccion_eur` sirven para márgenes, no como variable dependiente principal."
    )
    lines.append("")
    lines.append(
        "Las columnas necesarias para el rollup son: `id_pedido`, `fecha_venta`, `ciudad`, `canal_venta`, "
        "`venta_neta_sin_iva_eur`, `pvp_bruto_eur`, `descuento_pct`, `coste_produccion_eur` y `cantidad_unidades`; "
        "desde `pedidos.csv` se usan `fecha_pedido`, `ciudad`, `num_articulos`, `importe_bruto_con_iva_eur`, "
        "`importe_neto_sin_iva_eur` y `coste_total_eur` para control."
    )
    lines.append("")

    lines.append("## 5. Preparación para MMM")
    lines.append("")
    mmm_rows = [
        ["ventas agregadas", "OK", "`venta_neta_sin_iva_eur` por fecha-ciudad"],
        ["inversión por canal", "OK", "`inversion_medios_semanal.csv` por semana-ciudad-canal"],
        ["tráfico/señal digital", "OK", "`trafico_tienda_web_diario.csv` por fecha-ciudad"],
        ["calendario/festivos", "OK", "`calendario_ciudad.csv` por fecha-ciudad"],
        ["dimensión geográfica", "OK" if is_ten_city_case else "REVISAR", f"{len(reference_cities)} ciudades"],
        ["compatibilidad temporal", "REQUIERE DECISIÓN", "ventas/tráfico/calendario diario; inversión semanal"],
        ["dimensión producto", "BLOQUEANTE PARA SKU" if validation['ventas_lineas_scan']['orphan_sku_count'] else "OK", "Validar FK sku antes de análisis por producto"],
        ["dimensión cliente", "BLOQUEANTE PARA CRM" if validation['pedidos_scan']['orphan_client_count'] else "OK", "Validar FK id_cliente antes de análisis cliente"],
    ]
    lines.append(md_table(["ingrediente", "estado", "observación"], mmm_rows))
    lines.append("")
    lines.append(
        "Granularidad recomendada para el MMM: **semanal por ciudad**. La razón técnica es que la inversión ya está "
        "semanalizada, los efectos publicitarios suelen modelarse con adstock/saturación en ventanas semanales y la "
        "agregación reduce ruido operativo diario. Mantener un dataset diario auxiliar es útil para QA y para agregar "
        "calendario/tráfico correctamente, pero no conviene forzar inversión semanal a diaria salvo como asignación "
        "técnica controlada para construir features."
    )
    lines.append("")

    lines.append("## 6. Salidas generadas")
    lines.append("")
    generated_rows = [
        ["perfil_archivos.csv", output_dir / "perfil_archivos.csv"],
        ["columnas_tipos_nulos.csv", output_dir / "columnas_tipos_nulos.csv"],
        ["incidencias_detectadas.csv", output_dir / "incidencias_detectadas.csv"],
        ["inventario_ciudades.csv", output_dir / "inventario_ciudades.csv"],
        ["auditoria_inicial.md", PROJECT_ROOT / "reports" / "auditoria_inicial.md"],
    ]
    lines.append(md_table(["archivo", "ruta"], generated_rows))
    lines.append("")
    lines.append("## 7. Conclusión")
    lines.append("")
    if critical_count:
        lines.append(
            "La base **no debería pasar todavía a fase 2 sin documentar/aceptar las incidencias críticas**. "
            "Para un MMM agregado por fecha-ciudad, las tablas de calendario, tráfico, inversión y ventas parecen "
            "aportar los ingredientes mínimos, pero las relaciones con clientes/productos deben corregirse o excluirse "
            "explícitamente del alcance analítico."
        )
    else:
        lines.append(
            "La base puede pasar a fase 2 con una decisión explícita de granularidad semanal y controles de reconciliación "
            "en cada reconstrucción del master dataset."
        )

    return "\n".join(lines) + "\n"


def export_tables(
    profiles: list[dict[str, Any]],
    validation: dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv_rows(
        output_dir / "perfil_archivos.csv",
        [
            {
                "archivo": profile["file"],
                "filas": profile["row_count"],
                "columnas": profile["column_count"],
                "clave_primaria_candidata": ",".join(profile["primary_key"]),
                "duplicados_clave": profile["primary_key_duplicate_count"],
                "nulos_clave": profile["primary_key_null_count"],
                "duplicados_fila": profile["full_row_duplicate_count"],
                "nota_duplicados_fila": profile["full_row_duplicate_note"],
                "rangos_temporales": json_dumps(profile["date_ranges"]),
                "ciudades": json_dumps(profile["city_values"]),
            }
            for profile in profiles
        ],
        [
            "archivo",
            "filas",
            "columnas",
            "clave_primaria_candidata",
            "duplicados_clave",
            "nulos_clave",
            "duplicados_fila",
            "nota_duplicados_fila",
            "rangos_temporales",
            "ciudades",
        ],
    )

    column_rows: list[dict[str, Any]] = []
    for profile in profiles:
        for column in profile["columns"]:
            column_rows.append(
                {
                    "archivo": profile["file"],
                    "columna": column,
                    "tipo_inferido": profile["inferred_types"][column],
                    "nulos": profile["null_counts"].get(column, 0),
                    "porcentaje_nulos": round(profile["null_percentages"][column], 6),
                }
            )
    write_csv_rows(
        output_dir / "columnas_tipos_nulos.csv",
        column_rows,
        ["archivo", "columna", "tipo_inferido", "nulos", "porcentaje_nulos"],
    )

    issue_rows: list[dict[str, Any]] = []
    for profile in profiles:
        for issue in profile["anomalies"]:
            issue_rows.append(
                {
                    "origen": "perfilado",
                    "severidad": issue["severity"],
                    "validacion": issue["check"],
                    "casos": issue["count"],
                    "detalle": issue["detail"],
                    "muestras": json_dumps(issue.get("samples", [])),
                }
            )
    for issue in validation["issues"]:
        issue_rows.append(
            {
                "origen": "relacional",
                "severidad": issue["severity"],
                "validacion": issue["check"],
                "casos": issue["count"],
                "detalle": issue["detail"],
                "muestras": json_dumps(issue.get("samples", [])),
            }
        )
    write_csv_rows(
        output_dir / "incidencias_detectadas.csv",
        issue_rows,
        ["origen", "severidad", "validacion", "casos", "detalle", "muestras"],
    )

    write_csv_rows(
        output_dir / "inventario_ciudades.csv",
        [
            {
                "tabla": item["table"],
                "columna": item["column"],
                "n_ciudades": item["city_count"],
                "ciudades": ", ".join(item["cities"]),
            }
            for item in validation["city_inventory"]
        ],
        ["tabla", "columna", "n_ciudades", "ciudades"],
    )


def run_audit(
    data_dir: Path = DEFAULT_DATA_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    data_dir = data_dir.resolve()
    report_path = report_path.resolve()
    output_dir = output_dir.resolve()

    missing = [filename for filename in EXPECTED_FILES if not (data_dir / filename).exists()]
    if missing:
        raise FileNotFoundError(f"No se encontraron los CSV esperados en {data_dir}: {missing}")

    profiles = profile_all(data_dir)
    validation = validate_relations(data_dir)
    export_tables(profiles, validation, output_dir)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        build_markdown_report(profiles, validation, data_dir, output_dir),
        encoding="utf-8",
    )
    return {
        "profiles": profiles,
        "validation": validation,
        "report_path": str(report_path),
        "output_dir": str(output_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita los CSV base de K-MODA MMM.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_audit(args.data_dir, args.report_path, args.output_dir)
    print(f"Auditoría completada: {result['report_path']}")
    print(f"Tablas auxiliares: {result['output_dir']}")


if __name__ == "__main__":
    main()
