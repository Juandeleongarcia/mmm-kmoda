"""Executive Streamlit app for the current K-MODA MMM model."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.ticker import FuncFormatter, MaxNLocator

from src.app.charts import (
    ACCENT,
    BORDER,
    BRAND,
    INVESTMENT,
    MUTED,
    PANEL,
    TEXT,
    add_chart_note,
    apply_axis_labels,
    apply_chart_title,
    build_figure,
    channel_color,
    color_channel_ticks,
    euro_axis,
    extend_numeric_axis,
    finish_figure,
    label_hbars,
    plot_actual_vs_predicted_scatter,
    plot_annual_base_incremental,
    plot_base_incremental_donut,
    plot_base_vs_incremental_totals,
    plot_beta_reference,
    plot_channel_contribution,
    plot_channel_history,
    plot_channel_mix_donut,
    plot_channel_roi,
    plot_channel_roi_relative_donut,
    plot_media_coefficients,
    plot_real_vs_predicted,
    plot_saturation_curve,
    plot_simulator_comparison,
    plot_spend_vs_contribution,
    plot_yearly_benefits,
    roi_axis,
    style_legend,
)
from src.app.helpers import (
    annual_summary_table,
    channel_label,
    executive_channel_table,
    format_eur,
    format_eur_short,
    format_multiple,
    format_number,
    format_pct,
    format_pp,
    format_signed_eur_short,
    format_signed_multiple,
    media_coefficient_table,
    metric_rows_from_iterations,
    simulator_channel_table,
)
from src.app.loaders import (
    load_coefficients,
    load_contributions,
    load_coverage,
    load_model_results,
    load_predictions,
    missing_paths,
    modeled_scope_dataset_rows,
    prediction_series,
    summarize_dataset,
    weekly_channel_series,
)
from src.app.metrics import build_business_metrics, build_saturation_curve
from src.app.simulator import DEFAULT_TARGET_BUDGET, current_mix_summary, simulate_linear_reallocation


st.set_page_config(
    page_title="K-MODA MMM",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        /* ============================================================
           K-MODA MMM · Executive Dashboard v2 — Horizontal Nav
        ============================================================ */

        :root {
            --bg:           #eaecf0;
            --panel:        #ffffff;
            --panel-soft:   #f8fafc;
            --ink:          #0c2d28;
            --ink-mid:      #1a5c54;
            --text:         #1e293b;
            --muted:        #64748b;
            --border:       #dde3ec;
            --border-soft:  #edf2f7;
            --accent:       #f59e0b;
            --accent-dark:  #d97706;
            --accent-soft:  #fef3c7;
            --success:      #059669;
            --shadow-xs:    0 1px 3px rgba(12,45,40,0.05);
            --shadow-sm:    0 3px 12px rgba(12,45,40,0.07);
            --shadow:       0 8px 28px rgba(12,45,40,0.09);
            --shadow-lg:    0 20px 52px rgba(12,45,40,0.13);
            --r-sm:         10px;
            --r:            16px;
            --r-lg:         20px;
            --r-xl:         28px;
            --r-full:       999px;
        }

        /* --- Reset ------------------------------------------------ */
        html, body, [class*="css"] {
            font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        .stApp {
            background: linear-gradient(150deg, #edf1f7 0%, #e5eaf2 100%);
            color: var(--text);
        }

        .main .block-container {
            max-width: 1480px;
            padding-top: 0;
            padding-bottom: 4rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
        }

        h1, h2, h3, h4, h5 {
            color: var(--ink);
            letter-spacing: -0.025em;
        }

        /* --- Hide sidebar completely ------------------------------ */
        div[data-testid="stSidebar"] {
            display: none !important;
        }
        [data-testid="collapsedControl"] {
            display: none !important;
        }

        /* --- Top accent bar --------------------------------------- */
        .top-bar {
            height: 3px;
            background: linear-gradient(90deg, var(--ink) 0%, var(--ink-mid) 45%, var(--accent) 100%);
            margin: 0 -2.5rem;
        }

        /* --- App Header ------------------------------------------- */
        .app-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1.5rem;
            padding: 1.35rem 0 1.2rem 0;
            border-bottom: 1px solid var(--border-soft);
            margin-bottom: 0;
        }
        .app-header-left {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        .app-header-logo {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: linear-gradient(135deg, var(--ink) 0%, var(--ink-mid) 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .app-header-logo-text {
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: -0.02em;
        }
        .app-header-brand {
            display: flex;
            flex-direction: column;
            gap: 0.05rem;
        }
        .app-header-eyebrow {
            font-size: 0.62rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: var(--accent-dark);
            font-weight: 700;
            line-height: 1;
        }
        .app-header-title {
            color: var(--ink);
            font-size: 1.15rem;
            font-weight: 800;
            line-height: 1.1;
            letter-spacing: -0.03em;
        }
        .app-header-badge {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            background: transparent;
            color: var(--muted);
            border: 1px solid var(--border);
            border-radius: var(--r-full);
            padding: 0.32rem 0.85rem;
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .app-header-badge-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #34d399;
            flex-shrink: 0;
        }

        /* --- Horizontal Pill Navigation (st.tabs override) -------- */
        .stTabs {
            margin-top: 0 !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.3rem !important;
            background: rgba(12,45,40,0.055) !important;
            border-radius: var(--r-full) !important;
            padding: 0.32rem !important;
            border: 1px solid rgba(12,45,40,0.08) !important;
            flex-wrap: nowrap !important;
            overflow-x: auto !important;
            scrollbar-width: none !important;
            margin-bottom: 1.75rem !important;
        }
        .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
            display: none;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: var(--r-full) !important;
            background: transparent !important;
            color: var(--muted) !important;
            padding: 0.48rem 1.1rem !important;
            font-weight: 600 !important;
            font-size: 0.855rem !important;
            border: none !important;
            white-space: nowrap !important;
            letter-spacing: 0.005em !important;
            flex-shrink: 0 !important;
            transition: color 0.15s ease !important;
        }
        .stTabs [aria-selected="true"] {
            background: var(--ink) !important;
            color: #ffffff !important;
            box-shadow: 0 2px 10px rgba(12,45,40,0.22) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
        }
        /* Tab panel: no extra padding */
        .stTabs [data-baseweb="tab-panel"] {
            padding-top: 0 !important;
        }

        /* --- Hero Card -------------------------------------------- */
        .hero-card {
            border-radius: var(--r-xl);
            padding: 1.8rem 2.4rem;
            background: linear-gradient(135deg, #0b2925 0%, #174f4a 52%, #1c6860 100%);
            margin-bottom: 1.75rem;
            box-shadow: var(--shadow-lg);
            position: relative;
            overflow: hidden;
        }
        .hero-card::before {
            content: "";
            position: absolute;
            top: -55px; right: -35px;
            width: 280px; height: 280px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(245,158,11,0.17) 0%, transparent 68%);
            pointer-events: none;
        }
        .hero-kicker {
            color: rgba(245,158,11,0.9);
            text-transform: uppercase;
            font-size: 0.66rem;
            font-weight: 700;
            letter-spacing: 0.18em;
            margin-bottom: 0.5rem;
        }
        .hero-title {
            color: #ffffff;
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.04em;
            margin-bottom: 0.5rem;
        }
        .hero-copy {
            color: rgba(255,255,255,0.62);
            font-size: 0.9rem;
            line-height: 1.65;
            max-width: 720px;
        }

        /* --- Section Header --------------------------------------- */
        .section-shell {
            padding: 0.2rem 0 1.3rem 0;
        }
        .section-kicker {
            display: inline-flex;
            align-items: center;
            background: rgba(12,45,40,0.07);
            color: var(--ink);
            border-radius: var(--r-full);
            padding: 0.2rem 0.78rem;
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            margin-bottom: 0.65rem;
        }
        .section-title {
            color: var(--ink);
            font-size: 1.6rem;
            font-weight: 800;
            line-height: 1.1;
            letter-spacing: -0.038em;
            margin-bottom: 0.4rem;
        }
        .section-intro {
            color: var(--muted);
            font-size: 0.91rem;
            max-width: 820px;
            line-height: 1.65;
        }

        /* --- Metric Cards ----------------------------------------- */
        .metric-card {
            border: 1px solid var(--border);
            border-radius: var(--r-lg);
            background: var(--panel);
            padding: 1.15rem 1.25rem 1.1rem;
            min-height: 116px;
            box-shadow: var(--shadow-sm);
            position: relative;
            overflow: hidden;
        }
        .metric-card::before {
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: var(--border);
            border-radius: var(--r-lg) var(--r-lg) 0 0;
        }
        .metric-card.accent {
            background: linear-gradient(165deg, #fffbf0 0%, #ffffff 100%);
            border-color: rgba(245,158,11,0.16);
        }
        .metric-card.accent::before {
            background: linear-gradient(90deg, var(--accent) 0%, #fbbf24 100%);
        }
        .metric-card.soft {
            background: linear-gradient(165deg, #f0f9f7 0%, #ffffff 100%);
            border-color: rgba(12,45,40,0.09);
        }
        .metric-card.soft::before {
            background: linear-gradient(90deg, var(--ink) 0%, #2a9d8f 100%);
        }
        .metric-label {
            color: var(--muted);
            font-size: 0.67rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            margin-bottom: 0.45rem;
            margin-top: 0.25rem;
        }
        .metric-value {
            color: var(--ink);
            font-size: 2.0rem;
            font-weight: 800;
            line-height: 1.0;
            letter-spacing: -0.048em;
            margin-bottom: 0.35rem;
        }
        .metric-note {
            color: var(--muted);
            font-size: 0.78rem;
            line-height: 1.45;
        }

        /* --- Native st.metric ------------------------------------ */
        div[data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: var(--r-lg);
            padding: 1.1rem 1.2rem;
            box-shadow: var(--shadow-sm);
            min-height: 104px;
        }
        div[data-testid="stMetricLabel"] {
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-size: 0.66rem;
            font-weight: 700;
        }
        div[data-testid="stMetricValue"] {
            color: var(--ink);
            font-size: 1.72rem;
            font-weight: 800;
            line-height: 1.08;
            letter-spacing: -0.032em;
        }
        div[data-testid="stMetricDelta"] {
            color: var(--muted);
            font-size: 0.83rem;
            font-weight: 600;
        }

        /* --- Info Box --------------------------------------------- */
        .info-box {
            border: 1px solid var(--border);
            border-left: 4px solid var(--ink);
            border-radius: var(--r);
            padding: 0.9rem 1.25rem;
            background: var(--panel);
            color: var(--text);
            margin: 0.5rem 0 0.9rem 0;
            box-shadow: var(--shadow-xs);
        }
        .info-box.warning {
            border-left-color: var(--accent);
            background: #fffef7;
            border-color: rgba(245,158,11,0.18);
            border-left-color: var(--accent);
        }
        .info-title {
            color: var(--ink);
            font-size: 0.85rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
            letter-spacing: -0.01em;
        }
        .info-body {
            color: var(--muted);
            font-size: 0.84rem;
            line-height: 1.58;
        }

        /* --- Charts & Images ------------------------------------- */
        div[data-testid="stImage"] {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: var(--r-lg);
            box-shadow: var(--shadow-sm);
            padding: 0.5rem;
            overflow: hidden;
        }
        div[data-testid="stImage"] img {
            border-radius: 14px;
        }

        /* --- DataFrames ------------------------------------------ */
        div[data-testid="stDataFrame"] {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: var(--r-lg);
            box-shadow: var(--shadow-sm);
            padding: 0.25rem 0.25rem 0.1rem;
        }

        /* --- Expanders ------------------------------------------- */
        div[data-testid="stExpander"] {
            background: var(--panel);
            border: 1px solid var(--border) !important;
            border-radius: var(--r-lg);
            box-shadow: var(--shadow-xs);
        }
        div[data-testid="stExpander"] details summary p {
            color: var(--ink);
            font-weight: 700;
            font-size: 0.88rem;
        }

        /* --- Form controls --------------------------------------- */
        .stSelectbox label,
        .stNumberInput label,
        .stRadio label {
            color: var(--ink);
            font-weight: 600;
            font-size: 0.86rem;
        }
        .stSelectbox div[data-baseweb="select"] > div,
        .stNumberInput input {
            border-radius: 12px !important;
            border-color: var(--border) !important;
            background: var(--panel) !important;
            box-shadow: var(--shadow-xs) !important;
        }

        /* --- Divider --------------------------------------------- */
        hr {
            border: none;
            border-top: 1px solid var(--border-soft);
            margin: 1.5rem 0;
        }

        /* --- Spacing helpers ------------------------------------- */
        .gap-sm  { height: 0.5rem; }
        .gap-md  { height: 0.85rem; }
        .gap-lg  { height: 1.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_app_header() -> None:
    st.markdown(
        """
        <div class="top-bar"></div>
        <div class="app-header">
            <div class="app-header-left">
                <div class="app-header-logo">
                    <span class="app-header-logo-text">KM</span>
                </div>
                <div class="app-header-brand">
                    <div class="app-header-eyebrow">Marketing Mix Modeling</div>
                    <div class="app-header-title">K-MODA Analytics</div>
                </div>
            </div>
            <div class="app-header-badge">
                <div class="app-header-badge-dot"></div>
                Modelo intacto &middot; Solo lectura
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_state(paths: list[Any]) -> None:
    st.error("Faltan archivos necesarios para abrir la app.")
    st.write("Revisa estas rutas antes de ejecutar el dashboard:")
    for path in paths:
        st.code(str(path))


def render_hero(title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-kicker">Resumen Ejecutivo</div>
            <div class="hero-title">{title}</div>
            <div class="hero-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(kicker: str, title: str, intro: str) -> None:
    st.markdown(
        f"""
        <div class="section-shell">
            <div class="section-kicker">{kicker}</div>
            <div class="section-title">{title}</div>
            <div class="section-intro">{intro}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, value: str, note: str, tone: str = "default") -> None:
    tone_class = "" if tone == "default" else f" {tone}"
    note_html = f'<div class="metric-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="metric-card{tone_class}">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_box(title: str, body: str, warning: bool = False) -> None:
    warning_class = " warning" if warning else ""
    st.markdown(
        f"""
        <div class="info-box{warning_class}">
            <div class="info-title">{title}</div>
            <div class="info-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_decomposition_block(
    title: str,
    decomposition: dict[str, Any],
    *,
    chart_title: str,
    chart_note: str,
    subtitle: str | None = None,
    info_title: str | None = None,
    note_override: str | None = None,
    show_total: bool = True,
) -> None:
    st.markdown(f"**{title}**")
    if subtitle:
        st.markdown(subtitle)

    if show_total:
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card(
                "Total modelado",
                format_eur_short(decomposition["total_modelado_eur"], 1),
                "",
                "soft",
            )
        with c2:
            render_metric_card(
                decomposition["base_label"],
                format_eur_short(decomposition["base_eur"], 1),
                f"{format_number(decomposition['base_pct'], 1)}% del total",
                "soft",
            )
        with c3:
            render_metric_card(
                decomposition["incremental_label"],
                format_eur_short(decomposition["incremental_eur"], 1),
                f"{format_number(decomposition['incremental_pct'], 1)}% del total",
                "accent",
            )
    else:
        c1, c2 = st.columns(2)
        with c1:
            render_metric_card(
                decomposition["base_label"],
                format_eur_short(decomposition["base_eur"], 1),
                f"{format_number(decomposition['base_pct'], 1)}% del total",
                "soft",
            )
        with c2:
            render_metric_card(
                decomposition["incremental_label"],
                format_eur_short(decomposition["incremental_eur"], 1),
                f"{format_number(decomposition['incremental_pct'], 1)}% del total",
                "accent",
            )

    plot_with_close(
        plot_base_incremental_donut(
            decomposition,
            title=chart_title,
            note=chart_note,
            base_label=decomposition["base_label"],
            incremental_label=decomposition["incremental_label"],
        )
    )
    render_info_box(info_title or title, note_override or str(decomposition["note"]))


def plot_with_close(figure: Any) -> None:
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def plot_roi_comparison(channel_metrics: list[dict[str, Any]], margin_rate: float) -> Any:
    ordered = sorted(channel_metrics, key=lambda row: float(row.get("roi", 0.0)), reverse=True)
    labels = [channel_label(str(row["channel"])) for row in ordered]
    channels = [str(row["channel"]) for row in ordered]
    sales_roi = [float(row.get("roi", 0.0)) for row in ordered]
    margin_roi = [float(row.get("roi_margin", 0.0)) for row in ordered]
    positions = list(range(len(labels)))
    edge_colors = [channel_color(channel) for channel in channels]
    height = max(5.9, len(labels) * 0.84)

    fig, ax = build_figure((12.0, height), grid_axis="x")
    sales_bars = ax.barh(
        [pos + 0.2 for pos in positions],
        sales_roi,
        height=0.34,
        color=BRAND,
        edgecolor=edge_colors,
        linewidth=1.8,
        label="ROI sobre ventas",
    )
    margin_bars = ax.barh(
        [pos - 0.2 for pos in positions],
        margin_roi,
        height=0.34,
        color=ACCENT,
        edgecolor=edge_colors,
        linewidth=1.8,
        label=f"ROI ajustado ({format_number(margin_rate * 100, 0)}% margen)",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    color_channel_ticks(ax, channels)
    ax.invert_yaxis()
    apply_chart_title(ax, "Comparativa de ROI por canal")
    add_chart_note(ax, "Verde = ROI sobre ventas. Naranja = ROI ajustado por margen para una lectura mas prudente.")
    apply_axis_labels(ax, x_label="Retorno estimado por EUR invertido")
    ax.xaxis.set_major_formatter(FuncFormatter(roi_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    extend_numeric_axis(ax, sales_roi + margin_roi)
    label_hbars(ax, list(sales_bars), sales_roi, suffix="x", decimals=2)
    label_hbars(ax, list(margin_bars), margin_roi, suffix="x", decimals=2, text_color=ACCENT)
    style_legend(ax, loc="lower right", ncol=2)
    finish_figure(fig)
    return fig


def contribution_roi_table(channel_metrics: list[dict[str, Any]], margin_rate: float) -> list[dict[str, Any]]:
    return [
        {
            "Canal": channel_label(str(row["channel"])),
            "Inversion": format_eur_short(row["investment_eur"], 1),
            "% spend": format_pct(row["spend_pct"], 1),
            "Contribucion": format_eur_short(row["contribution_eur"], 1),
            "% contribucion": format_pct(row["contribution_pct"], 1),
            "ROI ventas": format_multiple(row["roi"], 1),
            f"ROI ajustado ({format_number(margin_rate * 100, 0)}%)": format_multiple(row["roi_margin"], 1),
            f"Beneficio ajustado ({format_number(margin_rate * 100, 0)}%)": format_eur_short(row["benefit_margin_eur"], 1),
            "Dif. share": format_pp(row["share_gap_pp"], 1),
            "Recomendacion": str(row["recommendation"]),
        }
        for row in channel_metrics
    ]


def channel_names_text(rows: list[dict[str, Any]], empty_text: str) -> str:
    if not rows:
        return empty_text
    return ", ".join(channel_label(str(row["channel"])) for row in rows)


def plot_margin_yearly_returns(rows: list[dict[str, Any]], margin_rate: float) -> Any:
    labels = [str(row["year"]) for row in rows]
    investment_values = [float(row.get("investment_eur", 0.0)) for row in rows]
    margin_contribution_values = [float(row.get("margin_contribution_eur", 0.0)) for row in rows]
    roi_values = [float(row.get("roi_margin", 0.0)) for row in rows]
    positions = list(range(len(labels)))

    fig, ax = build_figure((12.2, 5.4))
    ax.bar([pos - 0.2 for pos in positions], investment_values, width=0.38, color=INVESTMENT, label="Inversion")
    ax.bar(
        [pos + 0.2 for pos in positions],
        margin_contribution_values,
        width=0.38,
        color=BRAND,
        label=f"Contribucion ajustada ({format_number(margin_rate * 100, 0)}% margen)",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    apply_chart_title(ax, f"Inversion y retorno ajustado por margen ({format_number(margin_rate * 100, 0)}%) por ano")
    add_chart_note(ax, "La linea naranja destaca el ROI ajustado anual para localizar rapidamente el mejor ano.")
    apply_axis_labels(ax, x_label="Ano", y_label="EUR")
    ax.yaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_legend(ax, loc="upper left")

    ax2 = ax.twinx()
    ax2.plot(positions, roi_values, color=ACCENT, linewidth=2.8, marker="o", markersize=7)
    ax2.set_ylabel("ROI ajustado", color=MUTED, fontsize=11.5, labelpad=12)
    ax2.tick_params(colors=MUTED, labelsize=10.5, length=0, pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(BORDER)
    ax2.spines["right"].set_linewidth(0.9)
    ax2.yaxis.set_major_formatter(FuncFormatter(roi_axis))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))
    if roi_values:
        best_index = max(range(len(roi_values)), key=lambda index: roi_values[index])
        ax2.scatter(
            [positions[best_index]],
            [roi_values[best_index]],
            color=ACCENT,
            s=90,
            edgecolor=PANEL,
            linewidth=1.0,
            zorder=5,
        )
    for pos, value in zip(positions, roi_values):
        ax2.text(pos, value, f"{format_number(value, 2)}x", color=ACCENT, fontsize=9.4, ha="center", va="bottom", fontweight="bold")
    finish_figure(fig)
    return fig


def annual_margin_table(rows: list[dict[str, Any]], margin_rate: float) -> list[dict[str, Any]]:
    return [
        {
            "Ano": str(row["year"]),
            "Inversion": format_eur_short(row["investment_eur"], 1),
            "Contribucion incremental": format_eur_short(row["incremental_sales_eur"], 1),
            f"Contribucion ajustada ({format_number(margin_rate * 100, 0)}%)": format_eur_short(row["margin_contribution_eur"], 1),
            f"Beneficio ajustado ({format_number(margin_rate * 100, 0)}%)": format_eur_short(row["benefit_margin_eur"], 1),
            f"ROI ajustado ({format_number(margin_rate * 100, 0)}%)": format_multiple(row["roi_margin"], 2),
            "Baseline tecnico": format_eur_short(row["base_sales_eur"], 1),
            "Ventas modeladas": format_eur_short(row["predicted_sales_eur"], 1),
        }
        for row in rows
    ]


def final_metrics(model_results: dict[str, Any]) -> dict[str, Any]:
    best_model = str(model_results.get("best_model", "iteration_3_elastic_net"))
    iterations = model_results.get("iterations", {})
    if best_model in iterations:
        return iterations[best_model].get("metrics", {}).get("test", {})
    if iterations:
        last_key = list(iterations)[-1]
        return iterations[last_key].get("metrics", {}).get("test", {})
    return {}


@st.cache_data(show_spinner=False)
def cached_data() -> dict[str, Any]:
    model_results = load_model_results()
    contributions = load_contributions()
    coefficients = load_coefficients()
    coverage = load_coverage()
    dataset_summary = summarize_dataset()
    raw_predictions = load_predictions()
    weekly_predictions = prediction_series()
    scoped_rows = modeled_scope_dataset_rows()
    business_metrics = build_business_metrics(
        raw_predictions,
        weekly_predictions,
        contributions,
        coefficients,
        scoped_rows,
        model_results,
    )
    return {
        "model_results": model_results,
        "contributions": contributions,
        "coefficients": coefficients,
        "coverage": coverage,
        "dataset_summary": dataset_summary,
        "raw_predictions": raw_predictions,
        "weekly_predictions": weekly_predictions,
        "scoped_rows": scoped_rows,
        "business_metrics": business_metrics,
    }


# ─── Sections ────────────────────────────────────────────────────────────────

def section_home(data: dict[str, Any]) -> None:
    model_results = data["model_results"]
    coverage = data["coverage"]
    dataset_summary = data["dataset_summary"]
    business_metrics = data["business_metrics"]
    final_test_metrics = final_metrics(model_results)
    diagnostics = business_metrics["diagnostics"]
    sales_summary = business_metrics["sales_summary"]
    technical_view = sales_summary["technical_view"]
    business_view = sales_summary["business_view"]
    margin_rate = float(business_metrics.get("margin_rate", 0.0))
    best_year = business_metrics.get("best_year_margin")
    lead_channel = business_metrics["channel_metrics"][0] if business_metrics["channel_metrics"] else None
    iteration_rows = metric_rows_from_iterations(model_results.get("iterations", {}))
    period = f"{dataset_summary['first_week']} a {dataset_summary['last_week']}"

    # ── 1. Hero: título + subtítulo ───────────────────────────────────
    render_hero(
        "Visión ejecutiva del impacto de medios y eficiencia del mix actual",
        f"{format_number(dataset_summary['n_weeks'], 0)} semanas · {format_number(dataset_summary['n_modeled_cities'], 0)} ciudades · {format_number(coverage.get('actual_rows', 0), 0)} filas validadas · Periodo {period}.",
    )

    render_section_header(
        "Resumen",
        "Vista de 30 segundos",
        "Lectura ejecutiva del impacto comercial y la eficiencia del mix actual.",
    )

    # ── 2. KPIs principales — primera pantalla ────────────────────────
    kpi_top = st.columns(3)
    with kpi_top[0]:
        render_metric_card("R² del modelo", format_number(final_test_metrics.get("r2", 0.0), 4), "Capacidad explicativa en test", "accent")
    with kpi_top[1]:
        render_metric_card("Correlación semanal", format_number(diagnostics.get("correlation_weekly", 0.0), 3), "Seguimiento de la serie agregada", "soft")
    with kpi_top[2]:
        render_metric_card("ROI sobre ventas", format_multiple(business_metrics["total_roi_estimated"], 2), "Retorno estimado sobre inversion total", "accent")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    kpi_bot = st.columns(3)
    with kpi_bot[0]:
        render_metric_card(f"ROI ajustado ({format_number(margin_rate * 100, 0)}%)", format_multiple(business_metrics["total_roi_margin"], 2), "Con hipotesis de margen aplicada", "soft")
    with kpi_bot[1]:
        render_metric_card("Beneficio total estimado", format_eur_short(business_metrics["total_benefit_eur"], 1), "Contribucion menos inversion")
    with kpi_bot[2]:
        render_metric_card("Inversion total", format_eur_short(business_metrics["total_investment_eur"], 1), "Suma observada en ocho canales")

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    # ── 3. Lectura ejecutiva breve ────────────────────────────────────
    if best_year:
        exec_summary = (
            f"Mejor año por beneficio estimado: {best_year['year']} · "
            f"{format_eur_short(best_year['benefit_margin_eur'], 1)} · "
            f"ROI {format_multiple(best_year['roi_margin'], 2)}. "
            f"Canal lider: {channel_label(str(lead_channel['channel'])) if lead_channel else '—'}."
        )
    else:
        exec_summary = (
            f"Canal lider: {channel_label(str(lead_channel['channel'])) if lead_channel else '—'}. "
            f"ROI sobre ventas: {format_multiple(business_metrics['total_roi_estimated'], 2)}."
        )
    render_info_box("Lectura ejecutiva", exec_summary)

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    # ── 4. Comparacion de iteraciones ────────────────────────────────
    if iteration_rows:
        st.markdown("#### Comparacion real entre iteraciones")
        first_iteration = iteration_rows[0]
        middle_iteration = iteration_rows[1] if len(iteration_rows) > 2 else None
        final_iteration = iteration_rows[-1]
        r2_improvement_total = float(final_iteration["R2 test"]) - float(first_iteration["R2 test"])

        it1, it2, it3, it4 = st.columns(4)
        with it1:
            render_metric_card(
                "R2 primer modelo",
                format_number(first_iteration["R2 test"], 4),
                f"{first_iteration['Modelo']} - {first_iteration['Especificacion']}",
                "soft",
            )
        with it2:
            render_metric_card(
                "R2 intermedio",
                format_number(middle_iteration["R2 test"], 4) if middle_iteration else "-",
                f"{middle_iteration['Modelo']} - {middle_iteration['Especificacion']}" if middle_iteration else "Sin iteracion intermedia comparable",
            )
        with it3:
            render_metric_card(
                "R2 modelo final",
                format_number(final_iteration["R2 test"], 4),
                f"{final_iteration['Modelo']} - {final_iteration['Especificacion']}",
                "accent",
            )
        with it4:
            render_metric_card(
                "Mejora vs primer modelo",
                format_number(r2_improvement_total, 4),
                f"{first_iteration['Features']} -> {final_iteration['Features']} features comparables",
                "soft",
            )

        st.dataframe(iteration_rows, use_container_width=True, hide_index=True)
        render_info_box(
            "Lectura de la evolucion",
            f"El modelo final mejora el R2 test en {format_number(r2_improvement_total, 4)} frente al primer modelo, usando solo metricas realmente disponibles y comparables. La comparacion muestra especificacion, numero de features y calidad de ajuste; no inventa ROI ni contribuciones historicas.",
        )

        st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    extra_cols = st.columns(2)
    with extra_cols[0]:
        render_metric_card("Canal lider", channel_label(str(lead_channel["channel"])) if lead_channel else "-", "Mayor contribucion estimada")
    with extra_cols[1]:
        render_metric_card("Contribucion incremental", format_eur_short(business_metrics["total_contribution_eur"], 1), "Ventas atribuibles a medios", "soft")

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    # ── 5. Detalle técnico (expander) ────────────────────────────────
    with st.expander("Ver detalle tecnico del modelo", expanded=False):
        t1, t2 = st.columns(2)
        with t1:
            render_metric_card(
                "Baseline neutral",
                format_eur_short(technical_view["base_eur"], 1),
                f"{format_number(technical_view['base_pct'], 1)}% del modelado",
            )
        with t2:
            render_metric_card(
                "Incremental tecnico",
                format_eur_short(technical_view["incremental_eur"], 1),
                f"{format_number(technical_view['incremental_pct'], 1)}% del modelado",
            )

        st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

        render_decomposition_block(
            "Descomposicion tecnica del modelo",
            technical_view,
            chart_title="Descomposicion tecnica del modelo",
            chart_note="Baseline neutral: mantiene controles y estructura, redefine medios en punto neutral.",
        )

        render_info_box(
            "Dos vistas complementarias",
            f"La descomposicion tecnica usa el baseline neutral del modelo. La vista de negocio aplica una hipotesis de base estructural del {format_number(business_view['assumption_share'] * 100, 0)}% del total modelado, mas intuitiva para direccion. No son la misma lectura y ninguna equivale a causalidad experimental. Para decisiones de inversion conviene apoyarse mas en evidencia relativa por canal que en un unico % de baseline.",
        )

        if sales_summary.get("base_warning"):
            st.warning("Warning metodologico: el baseline neutral del modelo queda por debajo del 20% de las ventas modeladas. Conviene revisar la reconstruccion de la ecuacion.")
        if sales_summary.get("negative_incremental_observations", 0) > 0:
            render_info_box(
                "Nota de descomposicion",
                f"{format_number(sales_summary['negative_incremental_observations'], 0)} observaciones con incremental negativo. Se mantienen sin clipping para reproducir exactamente el total modelado.",
                warning=True,
            )

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    # ── 6. Vista orientativa de negocio — gráfico abajo y más pequeño ─
    st.markdown("#### Vista orientativa de negocio")
    bv_cols = st.columns(2)
    with bv_cols[0]:
        render_metric_card(
            business_view["base_label"],
            format_eur_short(business_view["base_eur"], 1),
            f"{format_number(business_view['base_pct'], 1)}% del total",
            "soft",
        )
    with bv_cols[1]:
        render_metric_card(
            business_view["incremental_label"],
            format_eur_short(business_view["incremental_eur"], 1),
            f"{format_number(business_view['incremental_pct'], 1)}% del total",
            "accent",
        )

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    _, donut_col, _ = st.columns([1, 2, 1])
    with donut_col:
        plot_with_close(
            plot_base_incremental_donut(
                business_view,
                title="Vista orientativa de negocio",
                note="Lectura ejecutiva para toma de decisiones de inversion.",
                base_label=business_view["base_label"],
                incremental_label=business_view["incremental_label"],
            )
        )

    render_info_box(
        "Lectura orientativa",
        f"Lectura orientativa para direccion: {format_number(business_view['base_pct'], 0)}% base estructural y "
        f"{format_number(business_view['incremental_pct'], 0)}% incremental sobre el total modelado.",
    )

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    # ── 7. Gráfico anual y cierre ─────────────────────────────────────
    plot_with_close(plot_margin_yearly_returns(business_metrics["annual_summary"], margin_rate))

    if best_year:
        render_info_box(
            "Lectura ejecutiva",
            f"Mejor año por beneficio estimado: {best_year['year']} · {format_eur_short(best_year['benefit_margin_eur'], 1)} · ROI {format_multiple(best_year['roi_margin'], 2)}. Canal lider: {channel_label(str(lead_channel['channel'])) if lead_channel else '—'}.",
        )

    render_info_box(
        "Metodologia",
        f"ROI sobre ventas = vision optimista. ROI ajustado ({format_number(margin_rate * 100, 0)}% margen) = lectura de negocio. El margen es una hipotesis, no un dato contable real.",
        warning=True,
    )


def section_model(data: dict[str, Any]) -> None:
    model_results = data["model_results"]
    raw_predictions = data["raw_predictions"]
    weekly_predictions = data["weekly_predictions"]
    business_metrics = data["business_metrics"]
    final_test_metrics = final_metrics(model_results)
    diagnostics = business_metrics["diagnostics"]
    beta_summary = business_metrics["beta_summary"]
    sales_summary = business_metrics["sales_summary"]

    render_section_header(
        "Modelo MMM",
        "Diagnóstico del modelo",
        "Ajuste sobre test, correlación y lectura del intercepto en especificación log-log.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("R² test", format_number(final_test_metrics.get("r2", 0.0), 4), f"{format_number(final_test_metrics.get('r2', 0.0) * 100, 1)}% variación explicada", "accent")
    with c2:
        render_metric_card("Correlación semanal", format_number(diagnostics.get("correlation_weekly", 0.0), 3), "Seguimiento de la serie agregada", "soft")
    with c3:
        render_metric_card("RMSE test", format_eur(final_test_metrics.get("rmse", 0.0), 0), "Error cuadratico medio")
    with c4:
        render_metric_card("MAE test", format_eur(final_test_metrics.get("mae", 0.0), 0), "Error absoluto medio")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.3, 1.0])
    with left:
        plot_with_close(plot_real_vs_predicted(weekly_predictions))
    with right:
        plot_with_close(plot_actual_vs_predicted_scatter(raw_predictions))

    render_info_box(
        "R² y correlación",
        "R² mide cuanta variacion de ventas explica el modelo. La correlación mide si la forma de la serie predicha sigue a la real. Se complementan.",
    )

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_metric_card("Beta 0 (log)", format_number(beta_summary["beta0_log"], 4), "Intercepto en espacio logaritmico", "accent")
    with c6:
        render_metric_card("Beta 0 en EUR", format_eur(beta_summary["beta0_reference_sales_eur"], 0), "Referencia cuando features = 0")
    with c7:
        render_metric_card("Baseline neutral por observacion", format_eur(beta_summary["avg_base_sales_per_observation_eur"], 0), "Escenario tecnico de baseline neutral del modelo", "soft")
    with c8:
        render_metric_card("MAE reconstruccion", format_eur(beta_summary["reconstruction_mae_eur"], 6), "Precision de ecuacion reconstruida")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    left, right = st.columns([0.95, 1.05])
    with left:
        plot_with_close(plot_beta_reference(beta_summary))
    with right:
        plot_with_close(plot_media_coefficients(business_metrics["media_coefficients"]))

    plot_with_close(plot_base_vs_incremental_totals(sales_summary))

    render_info_box(
        "Interpretacion de beta 0",
        "En especificacion log-log, beta 0 es el intercepto de la ecuacion, no directamente el baseline neutral en EUR. La app muestra las dos lecturas por separado.",
        warning=True,
    )

    render_info_box(
        "Control de reconstruccion",
        f"La reconstruccion analitica usada por la app difiere {format_eur_short(sales_summary['reconstruction_gap_vs_official_eur'], 1)} frente a la prediccion oficial, equivalente a {format_pct(sales_summary['reconstruction_gap_vs_official_pct'], 2)}. Se muestra solo como control de consistencia.",
    )

    with st.expander("Detalle tabular del modelo", expanded=False):
        st.markdown("#### Coeficientes de medios")
        st.dataframe(media_coefficient_table(business_metrics["media_coefficients"]), use_container_width=True, hide_index=True)


def section_contribution_roi(data: dict[str, Any]) -> None:
    business_metrics = data["business_metrics"]
    margin_rate = float(business_metrics.get("margin_rate", 0.0))
    potenciar = business_metrics.get("potenciar_channels", [])
    mantener = business_metrics.get("mantener_channels", [])
    revisar = business_metrics.get("revisar_channels", [])
    under = business_metrics.get("most_underinvested")
    over = business_metrics.get("most_overinvested")
    strongest_margin_channel = business_metrics.get("strongest_margin_channel")

    render_section_header(
        "ROI",
        "ROI y contribución por canal",
        "Quien pesa mas, quien rinde mejor y quien esta por encima o por debajo de su share de gasto.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Contribucion incremental", format_eur_short(business_metrics["total_contribution_eur"], 1), "Ventas atribuibles a medios", "soft")
    with c2:
        render_metric_card("Inversion total", format_eur_short(business_metrics["total_investment_eur"], 1), "Suma observada en todos los canales")
    with c3:
        render_metric_card("ROI sobre ventas", format_multiple(business_metrics["total_roi_estimated"], 2), "Retorno estimado global", "accent")
    with c4:
        render_metric_card(f"ROI ajustado ({format_number(margin_rate * 100, 0)}%)", format_multiple(business_metrics["total_roi_margin"], 2), "Con hipotesis de margen", "soft")

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    c5, c6, c7 = st.columns(3)
    with c5:
        render_metric_card("Beneficio bruto estimado", format_eur_short(business_metrics["total_benefit_eur"], 1), "Contribucion menos inversion")
    with c6:
        render_metric_card(f"Beneficio ajustado ({format_number(margin_rate * 100, 0)}%)", format_eur_short(business_metrics["total_benefit_margin_eur"], 1), "Con hipotesis de margen", "accent")
    with c7:
        render_metric_card("Hipotesis de margen", format_pct(margin_rate * 100, 0), "Parametro configurable", "soft")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_metric_card("Mediana gap share", format_pp(business_metrics["share_gap_median_pp"], 1), "Referencia SOS vs SOC del mix")
    with s2:
        render_metric_card(f"Mediana ROI ajustado ({format_number(margin_rate * 100, 0)}%)", format_multiple(business_metrics["roi_margin_median"], 2), "Referencia central de eficiencia", "soft")
    with s3:
        render_metric_card("Mayor gap positivo", channel_label(str(under["channel"])) if under else "-", format_pp(under["share_gap_pp"], 1) if under else "Sin datos", "accent")
    with s4:
        render_metric_card("Mayor ROI ajustado", channel_label(str(strongest_margin_channel["channel"])) if strongest_margin_channel else "-", format_multiple(strongest_margin_channel["roi_margin"], 2) if strongest_margin_channel else "Sin datos", "soft")

    render_info_box(
        "ROI ventas vs ROI ajustado",
        f"ROI sobre ventas = vision optimista del retorno. ROI ajustado ({format_number(margin_rate * 100, 0)}% margen) = lectura de negocio mas conservadora. El margen es una hipotesis.",
    )

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        plot_with_close(plot_channel_mix_donut(business_metrics["channel_metrics"]))
    with right:
        plot_with_close(plot_channel_roi_relative_donut(business_metrics["channel_metrics"]))
        st.caption("Eficiencia relativa entre canales. No representa causalidad experimental.")

    left, right = st.columns(2)
    with left:
        plot_with_close(plot_channel_contribution(business_metrics["channel_metrics"]))
    with right:
        plot_with_close(plot_roi_comparison(business_metrics["channel_metrics"], margin_rate))

    plot_with_close(plot_spend_vs_contribution(business_metrics["channel_metrics"]))

    with st.expander("Tabla ejecutiva por canal", expanded=False):
        st.dataframe(contribution_roi_table(business_metrics["channel_metrics"], margin_rate), use_container_width=True, hide_index=True, height=390)

    if under and over:
        render_info_box(
            "Lectura del mix",
            f"{channel_label(str(under['channel']))} aporta {format_pp(under['share_gap_pp'], 1)} por encima de su peso en gasto. {channel_label(str(over['channel']))} muestra la brecha relativa mas negativa.",
        )

    render_info_box(
        "SOS vs SOC",
        f"Se compara Share of Spend con Share of Contribution. Un gap positivo indica que el canal aporta mas de lo que pesa en presupuesto; un gap negativo, menos. La mediana actual del gap es {format_pp(business_metrics['share_gap_median_pp'], 1)} y la mediana de ROI ajustado es {format_multiple(business_metrics['roi_margin_median'], 2)}. Es una lectura relativa del mix, no causalidad experimental.",
    )

    st.markdown("#### Recomendacion ejecutiva de inversion")
    r1, r2, r3 = st.columns(3)
    with r1:
        render_info_box("Invertir mas", channel_names_text(potenciar, "No hay canales claros para potenciar con la regla actual."))
    with r2:
        render_info_box("Mantener", channel_names_text(mantener, "No hay canales claros para mantener con la regla actual."))
    with r3:
        render_info_box("Reducir o revisar", channel_names_text(revisar, "No hay canales claros para revisar con la regla actual."))

    render_info_box(
        "Criterio de decision",
        "La recomendacion combina ROI, ROI ajustado, peso de contribucion, peso de gasto y gap de share. Para priorizar inversion conviene apoyarse mas en esta evidencia relativa por canal que en un unico % de baseline.",
        warning=True,
    )

    render_info_box(
        "Metodologia",
        f"ROI y contribucion estimados a partir del modelo actual. El ROI ajustado ({format_number(margin_rate * 100, 0)}% margen) no es un dato contable real ni evidencia causal experimental.",
        warning=True,
    )


def section_saturation(data: dict[str, Any]) -> None:
    business_metrics = data["business_metrics"]
    selected_channel = st.selectbox(
        "Canal",
        options=[str(row["channel"]) for row in business_metrics["channel_metrics"]],
        format_func=channel_label,
        key="saturation_channel",
    )
    channel_metric = business_metrics["by_channel"][selected_channel]
    weekly_rows = weekly_channel_series(selected_channel)
    curve_data = build_saturation_curve(channel_metric, weekly_rows)

    render_section_header(
        "Saturación",
        "Curvas de saturación",
        "Visualizacion de rendimientos decrecientes basada en la transformacion log(1+x) del modelo.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Coeficiente raw", format_number(channel_metric["coefficient_raw_feature_scale"], 4), "Pendiente sobre log(1+inversion)", "accent")
    with c2:
        render_metric_card("ROI actual", format_multiple(channel_metric["roi"], 2), "Retorno estimado del canal")
    with c3:
        render_metric_card("Inversion media semanal", format_eur(curve_data["average_investment_eur"], 0), "Promedio observado del canal", "soft")
    with c4:
        render_metric_card("Maximo semanal", format_eur(curve_data["max_observed_investment_eur"], 0), "Punto alto historico del canal")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)
    plot_with_close(plot_saturation_curve(curve_data, selected_channel))

    render_info_box(
        "Como leer la curva",
        "La pendiente se aplana al subir la inversion: intuicion clave de rendimientos decrecientes. Util para discutir redistribucion presupuestaria.",
    )
    render_info_box(
        "Metodologia",
        "Curvas orientativas. No representan una calibracion causal definitiva del modelo actual.",
        warning=True,
    )


def section_explorer(data: dict[str, Any]) -> None:
    business_metrics = data["business_metrics"]
    margin_rate = float(business_metrics.get("margin_rate", 0.0))
    selected_channel = st.selectbox(
        "Canal a explorar",
        options=[str(row["channel"]) for row in business_metrics["channel_metrics"]],
        format_func=channel_label,
        key="explorer_channel",
    )
    channel_metric = business_metrics["by_channel"][selected_channel]
    weekly_rows = weekly_channel_series(selected_channel)

    render_section_header(
        "Explorador",
        "Ficha de canal",
        "Metricas clave, recomendacion y evolucion historica de inversion por canal.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Inversion total", format_eur_short(channel_metric["investment_eur"], 1), "Acumulado en el alcance modelado", "accent")
    with c2:
        render_metric_card("Contribucion estimada", format_eur_short(channel_metric["contribution_eur"], 1), "Ventas incrementales del canal", "soft")
    with c3:
        render_metric_card("ROI sobre ventas", format_multiple(channel_metric["roi"], 2), "Contribucion / inversion")
    with c4:
        render_metric_card(f"ROI ajustado ({format_number(margin_rate * 100, 0)}%)", format_multiple(channel_metric["roi_margin"], 2), "Con hipotesis de margen")

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    c5, c6, c7, c8, c9 = st.columns(5)
    with c5:
        render_metric_card(f"Beneficio ajustado", format_eur_short(channel_metric["benefit_margin_eur"], 1), f"{format_number(margin_rate * 100, 0)}% margen")
    with c6:
        render_metric_card("Share of spend", format_pct(channel_metric["spend_pct"], 1), "Peso en inversion total")
    with c7:
        render_metric_card("Share of contribution", format_pct(channel_metric["contribution_pct"], 1), "Peso en contribucion")
    with c8:
        render_metric_card("Gap de share", format_pp(channel_metric["share_gap_pp"], 1), "Contribucion minus gasto")
    with c9:
        render_metric_card("Coeficiente raw", format_number(channel_metric["coefficient_raw_feature_scale"], 4), "Pendiente log(1+inversion)")

    render_info_box(
        f"Recomendacion: {channel_metric['recommendation']}",
        f"{channel_metric['recommendation_reason']} Gasto: {format_pct(channel_metric['spend_pct'], 1)} · Contribucion: {format_pct(channel_metric['contribution_pct'], 1)} · ROI ajustado: {format_multiple(channel_metric['roi_margin'], 2)}.",
    )

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.15, 1.0])
    with left:
        plot_with_close(plot_channel_history(weekly_rows, selected_channel))
    with right:
        plot_with_close(plot_spend_vs_contribution(business_metrics["channel_metrics"], highlight_channel=selected_channel))


def section_simulator(data: dict[str, Any]) -> None:
    business_metrics = data["business_metrics"]
    channel_metrics = business_metrics["channel_metrics"]
    current_summary = current_mix_summary(channel_metrics)

    render_section_header(
        "Simulador",
        "Escenario de reasignación",
        "Redistribuye el presupuesto aplicando el ROI actual por canal. No recalcula el modelo.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Presupuesto actual", format_eur_short(current_summary["budget_eur"], 1), "Inversion total observada", "soft")
    with c2:
        render_metric_card("Contribucion actual", format_eur_short(current_summary["contribution_eur"], 1), "Incremental estimada actual")
    with c3:
        render_metric_card("Beneficio actual", format_eur_short(current_summary["benefit_eur"], 1), "Contribucion menos inversion")
    with c4:
        render_metric_card("ROI actual", format_multiple(current_summary["roi"], 2), "Retorno del mix actual", "accent")

    render_info_box(
        "Herramienta de escenarios",
        "Aplica el ROI actual por canal al nuevo presupuesto. No recalcula el modelo, no optimiza causalmente ni incorpora efectos de adstock o saturacion.",
        warning=True,
    )

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)
    st.markdown("#### Controles del escenario")

    target_budget = st.number_input(
        "Presupuesto total objetivo (EUR)",
        min_value=0.0,
        value=float(DEFAULT_TARGET_BUDGET),
        step=100_000.0,
        format="%.0f",
    )
    st.caption("Introduce pesos relativos por canal. La app los normaliza para que sumen 100%.")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    weight_inputs: dict[str, float] = {}
    left_col, right_col = st.columns(2)
    for index, row in enumerate(channel_metrics):
        channel = str(row["channel"])
        target_col = left_col if index % 2 == 0 else right_col
        with target_col:
            weight_inputs[channel] = st.number_input(
                f"Peso — {channel_label(channel)}",
                min_value=0.0,
                value=round(float(row.get("spend_pct", 0.0)), 2),
                step=0.1,
                key=f"sim_weight_{index}",
            )
            st.caption(f"Actual: {format_eur_short(row['investment_eur'], 1)} · {format_pct(row['spend_pct'], 1)}")

    simulation = simulate_linear_reallocation(channel_metrics, target_budget, weight_inputs)
    scenario_summary = simulation["scenario_summary"]
    deltas = simulation["deltas"]
    simulation_rows = simulation["rows"]

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)
    st.markdown("#### Resultados del escenario")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Presupuesto nuevo", format_eur_short(scenario_summary["budget_eur"], 1), delta=format_signed_eur_short(deltas["budget_eur"], 1), delta_color="off")
    r2.metric("Contribucion estimada", format_eur_short(scenario_summary["contribution_eur"], 1), delta=format_signed_eur_short(deltas["contribution_eur"], 1), delta_color="off")
    r3.metric("Beneficio estimado", format_eur_short(scenario_summary["benefit_eur"], 1), delta=format_signed_eur_short(deltas["benefit_eur"], 1), delta_color="off")
    r4.metric("ROI total estimado", format_multiple(scenario_summary["roi"], 2), delta=format_signed_multiple(deltas["roi"], 2), delta_color="off")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    plot_with_close(plot_simulator_comparison(simulation_rows, current_key="current_investment_eur", new_key="new_investment_eur", title="Presupuesto actual vs escenario nuevo", x_label="Inversion (EUR)"))
    plot_with_close(plot_simulator_comparison(simulation_rows, current_key="current_contribution_eur", new_key="new_contribution_eur", title="Contribucion actual vs escenario nuevo", x_label="Contribucion estimada (EUR)"))

    with st.expander("Detalle del escenario por canal", expanded=False):
        st.dataframe(simulator_channel_table(simulation_rows), use_container_width=True, hide_index=True, height=390)


def section_annual_benefits(data: dict[str, Any]) -> None:
    business_metrics = data["business_metrics"]
    margin_rate = float(business_metrics.get("margin_rate", 0.0))
    annual_rows = business_metrics["annual_summary"]
    best_year = business_metrics.get("best_year_margin")
    strongest_roi_year = business_metrics.get("strongest_margin_roi_year")
    latest_year = annual_rows[-1] if annual_rows else None

    render_section_header(
        "Beneficios",
        "Análisis anual",
        "Inversion, contribucion, beneficio y ROI ajustado por año dentro del alcance modelado.",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Ultimo año", str(latest_year["year"]) if latest_year else "-", "Ultimo disponible en el alcance", "soft")
    with c2:
        render_metric_card("ROI ultimo año", format_multiple(latest_year["roi_margin"], 2) if latest_year else "-", "Ajustado por margen", "accent")
    with c3:
        render_metric_card("Mejor año por beneficio", format_eur_short(best_year["benefit_margin_eur"], 1) if best_year else "-", f"Año {best_year['year']}" if best_year else "Sin datos")
    with c4:
        render_metric_card("Mejor año por ROI", format_multiple(strongest_roi_year["roi_margin"], 2) if strongest_roi_year else "-", f"Año {strongest_roi_year['year']}" if strongest_roi_year else "Sin datos")

    st.markdown('<div class="gap-sm"></div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        plot_with_close(plot_margin_yearly_returns(annual_rows, margin_rate))
    with right:
        plot_with_close(plot_annual_base_incremental(annual_rows))

    with st.expander("Detalle anual", expanded=False):
        st.dataframe(annual_margin_table(annual_rows, margin_rate), use_container_width=True, hide_index=True)

    render_info_box(
        "Metodologia",
        "Por año: inversion observada vs diferencia entre prediccion completa y el baseline neutral del modelo. La diferencia = contribucion incremental estimada. Beneficio = contribucion menos inversion.",
    )


def section_conclusions(data: dict[str, Any]) -> None:
    business_metrics = data["business_metrics"]
    final_test_metrics = final_metrics(data["model_results"])
    diagnostics = business_metrics["diagnostics"]
    margin_rate = float(business_metrics.get("margin_rate", 0.0))
    potenciar = business_metrics["potenciar_channels"]
    mantener = business_metrics["mantener_channels"]
    revisar = business_metrics["revisar_channels"]
    best_year = business_metrics.get("best_year_margin")

    render_section_header(
        "Conclusiones",
        "Síntesis ejecutiva",
        "Recomendaciones de mix y lectura final del modelo para decision ejecutiva.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("R² test", format_number(final_test_metrics.get("r2", 0.0), 4), "Capacidad explicativa del modelo", "accent")
    with c2:
        render_metric_card("Correlacion semanal", format_number(diagnostics.get("correlation_weekly", 0.0), 3), "Seguimiento de la serie", "soft")
    with c3:
        render_metric_card(f"ROI ajustado ({format_number(margin_rate * 100, 0)}%)", format_multiple(business_metrics["total_roi_margin"], 2), "Retorno de negocio estimado")

    st.markdown('<div class="gap-md"></div>', unsafe_allow_html=True)

    render_info_box(
        "Invertir mas",
        channel_names_text(potenciar, "No hay canales claros en esta categoria con la regla actual."),
    )
    render_info_box(
        "Mantener",
        channel_names_text(mantener, "No hay canales claros en esta categoria con la regla actual."),
    )
    render_info_box(
        "Reducir o revisar",
        channel_names_text(revisar, "No hay canales claros en esta categoria con la regla actual."),
    )

    if best_year:
        render_info_box(
            "Lectura temporal",
            f"Mejor año por beneficio estimado: {best_year['year']} · {format_eur_short(best_year['benefit_eur'], 1)} · ROI {format_multiple(best_year['roi'], 2)}.",
        )

    render_info_box(
        "Disclaimers metodologicos",
        (
            "1. ROI estimado — no equivale a causalidad experimental. ROI ajustado aplica hipotesis de margen.<br>"
            "2. La lectura tecnica del baseline neutral y la vista ejecutiva/orientativa no son la misma lectura.<br>"
            "3. Curvas de saturacion son orientativas, no calibracion causal definitiva.<br>"
            "4. El simulador aplica ROI actual de forma lineal — no es optimizador causal."
        ),
        warning=True,
    )


# ─── Entry point ─────────────────────────────────────────────────────────────

def main() -> None:
    inject_style()

    missing = missing_paths()
    if missing:
        render_missing_state(missing)
        return

    data = cached_data()

    render_app_header()

    tabs = st.tabs([
        "Resumen",
        "Modelo",
        "ROI",
        "Saturación",
        "Explorador",
        "Simulador",
        "Beneficios",
        "Conclusiones",
    ])

    with tabs[0]:
        section_home(data)
    with tabs[1]:
        section_model(data)
    with tabs[2]:
        section_contribution_roi(data)
    with tabs[3]:
        section_saturation(data)
    with tabs[4]:
        section_explorer(data)
    with tabs[5]:
        section_simulator(data)
    with tabs[6]:
        section_annual_benefits(data)
    with tabs[7]:
        section_conclusions(data)


if __name__ == "__main__":
    main()
