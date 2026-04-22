"""Presentation helpers for the Streamlit MMM app."""

from __future__ import annotations

from typing import Any


CHANNEL_LABELS = {
    "inv_paid_search_eur": "Paid Search",
    "inv_video_online_eur": "Video Online",
    "inv_social_paid_eur": "Social Paid",
    "inv_exterior_eur": "Exterior",
    "inv_radio_local_eur": "Radio Local",
    "inv_prensa_eur": "Prensa",
    "inv_display_eur": "Display",
    "inv_email_crm_eur": "Email CRM",
}

CHANNEL_COLORS = {
    "inv_paid_search_eur": "#0F4C5C",
    "inv_video_online_eur": "#FF9F1C",
    "inv_social_paid_eur": "#2A9D8F",
    "inv_exterior_eur": "#7A8B99",
    "inv_radio_local_eur": "#C97C5D",
    "inv_prensa_eur": "#B8A04F",
    "inv_display_eur": "#5C6BC0",
    "inv_email_crm_eur": "#94B0DA",
}


def channel_label(channel: str) -> str:
    return CHANNEL_LABELS.get(channel, channel.replace("inv_", "").replace("_eur", "").replace("_", " ").title())


def channel_color(channel: str) -> str:
    return CHANNEL_COLORS.get(channel, "#6C7A89")


def format_number(value: Any, decimals: int = 0) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    formatted = f"{number:,.{decimals}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def format_pct(value: Any, decimals: int = 1) -> str:
    return f"{format_number(value, decimals)}%"


def format_signed_pct(value: Any, decimals: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    prefix = "+" if number > 0 else "-" if number < 0 else ""
    return f"{prefix}{format_number(abs(number), decimals)}%"


def format_pp(value: Any, decimals: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    prefix = "+" if number > 0 else ""
    return f"{prefix}{format_number(number, decimals)} pp"


def format_eur(value: Any, decimals: int = 0) -> str:
    return f"{format_number(value, decimals)} EUR"


def format_eur_short(value: Any, decimals: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)

    absolute = abs(number)
    if absolute >= 1_000_000_000:
        return f"{format_number(number / 1_000_000_000, decimals)} B EUR"
    if absolute >= 1_000_000:
        return f"{format_number(number / 1_000_000, decimals)} M EUR"
    if absolute >= 1_000:
        return f"{format_number(number / 1_000, decimals)} k EUR"
    return format_eur(number, decimals)


def format_signed_eur_short(value: Any, decimals: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    prefix = "+" if number > 0 else "-" if number < 0 else ""
    return prefix + format_eur_short(abs(number), decimals)


def format_multiple(value: Any, decimals: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{format_number(number, decimals)}x"


def format_signed_multiple(value: Any, decimals: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    prefix = "+" if number > 0 else "-" if number < 0 else ""
    return f"{prefix}{format_number(abs(number), decimals)}x"


def clean_iteration_name(name: str) -> str:
    mapping = {
        "iteration_1_ols_base": "OLS base",
        "iteration_2_ols_controls": "OLS mejorado",
        "iteration_3_elastic_net": "Ridge log-log final",
    }
    return mapping.get(name, name)


def iteration_specification(name: str) -> str:
    mapping = {
        "iteration_1_ols_base": "Medios + ciudad",
        "iteration_2_ols_controls": "Medios + trafico + calendario",
        "iteration_3_elastic_net": "Log-log regularizado + controles",
    }
    return mapping.get(name, name)


def metric_rows_from_iterations(iterations: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    previous_r2 = None
    for key, values in iterations.items():
        metrics = values.get("metrics", {})
        test = metrics.get("test", {})
        test_r2 = float(test.get("r2", 0))
        r2_delta = test_r2 - previous_r2 if previous_r2 is not None else None
        rows.append(
            {
                "Modelo": clean_iteration_name(key),
                "Especificacion": iteration_specification(key),
                "Features": len(values.get("features", [])),
                "R2 test": round(test_r2, 4),
                "RMSE test": round(float(test.get("rmse", 0)), 2),
                "MAE test": round(float(test.get("mae", 0)), 2),
                "Mejora R2 vs anterior": round(r2_delta, 4) if r2_delta is not None else "-",
            }
        )
        previous_r2 = test_r2
    return rows


def contribution_table(contributions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Canal": channel_label(str(row["channel"])),
            "Contribucion %": round(float(row["contribution_pct"]), 2),
            "Contribucion estimada": round(float(row["contribution_eur"]), 0),
        }
        for row in contributions
    ]


def executive_channel_table(channel_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Canal": channel_label(str(row["channel"])),
            "Inversion": format_eur_short(row["investment_eur"], 1),
            "% spend": format_pct(row["spend_pct"], 1),
            "Contribucion": format_eur_short(row["contribution_eur"], 1),
            "% contribucion": format_pct(row["contribution_pct"], 1),
            "ROI estimado": format_multiple(row["roi"], 1),
            "Beneficio estimado": format_eur_short(row["benefit_eur"], 1),
            "Dif. share": format_pp(row["share_gap_pp"], 1),
            "Coeficiente raw": format_number(row["coefficient_raw_feature_scale"], 4),
            "Recomendacion": str(row["recommendation"]),
        }
        for row in channel_metrics
    ]


def annual_summary_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Año": str(row["year"]),
            "Inversion": format_eur_short(row["investment_eur"], 1),
            "Contribucion estimada": format_eur_short(row["incremental_sales_eur"], 1),
            "Beneficio estimado": format_eur_short(row["benefit_eur"], 1),
            "ROI estimado": format_multiple(row["roi"], 2),
            "Baseline tecnico": format_eur_short(row["base_sales_eur"], 1),
            "Ventas modeladas": format_eur_short(row["predicted_sales_eur"], 1),
        }
        for row in rows
    ]


def media_coefficient_table(channel_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Canal": channel_label(str(row["channel"])),
            "Coeficiente raw": format_number(row["coefficient_raw_feature_scale"], 4),
            "Coeficiente estandarizado": format_number(row["coefficient_standardized"], 4),
            "ROI estimado": format_multiple(row["roi"], 2),
            "Contribucion %": format_pct(row["contribution_pct"], 1),
        }
        for row in channel_metrics
    ]


def simulator_channel_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Canal": channel_label(str(row["channel"])),
            "Inversion actual": format_eur_short(row["current_investment_eur"], 1),
            "Inversion nueva": format_eur_short(row["new_investment_eur"], 1),
            "% actual": format_pct(row["current_spend_pct"], 1),
            "% nuevo": format_pct(row["new_spend_pct"], 1),
            "Contribucion actual": format_eur_short(row["current_contribution_eur"], 1),
            "Contribucion nueva estimada": format_eur_short(row["new_contribution_eur"], 1),
            "ROI actual": format_multiple(row["current_roi"], 1),
            "ROI nuevo estimado": format_multiple(row["new_roi"], 1),
            "Beneficio actual estimado": format_eur_short(row["current_benefit_eur"], 1),
            "Beneficio nuevo estimado": format_eur_short(row["new_benefit_eur"], 1),
        }
        for row in rows
    ]
