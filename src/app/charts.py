"""Chart builders for the Streamlit MMM app."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from src.app.helpers import channel_color as helper_channel_color, channel_label, format_number


PAGE_BG = "#F5F7FA"
PANEL = "#FFFFFF"
BRAND = "#123B36"
TEXT = "#333333"
MUTED = "#667085"
GRID = "#E8EDF2"
BORDER = "#E4E7EC"
ACCENT = "#FF9F1C"
ACCENT_SOFT = "#FFE7C2"
INVESTMENT = "#C8D1DA"
BASE = "#B8C2CC"
SUCCESS = "#2A9D8F"

TITLE_SIZE = 16
LABEL_SIZE = 11.5
TICK_SIZE = 10.5
LEGEND_SIZE = 10.5
ANNOTATION_SIZE = 10.0
FIGURE_DPI = 144
GRID_STYLE = (0, (2.4, 3.4))


def channel_color(channel: str) -> str:
    return helper_channel_color(channel)


def parse_week(value: Any) -> datetime:
    return datetime.fromisoformat(str(value))


def format_currency_short(value: float, decimals: int = 1) -> str:
    absolute = abs(value)
    if absolute >= 1_000_000_000:
        return f"{format_number(value / 1_000_000_000, decimals)} B EUR"
    if absolute >= 1_000_000:
        return f"{format_number(value / 1_000_000, decimals)} M EUR"
    if absolute >= 1_000:
        return f"{format_number(value / 1_000, decimals)} k EUR"
    return f"{format_number(value, decimals)} EUR"


def euro_axis(value: float, _: int) -> str:
    return format_currency_short(value, 1 if abs(value) >= 1_000_000 else 0)


def pct_axis(value: float, _: int) -> str:
    return f"{format_number(value, 1)}%"


def roi_axis(value: float, _: int) -> str:
    return f"{format_number(value, 2)}x"


def build_figure(figsize: tuple[float, float], grid_axis: str = "y") -> tuple[Any, Any]:
    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DPI)
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)
    ax.grid(True, axis=grid_axis, color=GRID, alpha=0.92, linewidth=0.9, linestyle=GRID_STYLE)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=MUTED, labelsize=TICK_SIZE, length=0, pad=8)
    return fig, ax


def apply_chart_title(ax: Any, title: str) -> None:
    ax.set_title(title, loc="left", color=BRAND, fontsize=TITLE_SIZE, fontweight="bold", pad=18)


def apply_axis_labels(ax: Any, x_label: str | None = None, y_label: str | None = None) -> None:
    if x_label:
        ax.set_xlabel(x_label, color=MUTED, fontsize=LABEL_SIZE, labelpad=12)
    if y_label:
        ax.set_ylabel(y_label, color=MUTED, fontsize=LABEL_SIZE, labelpad=12)


def add_chart_note(ax: Any, text: str, y: float = 1.02) -> None:
    ax.text(0.0, y, text, transform=ax.transAxes, color=MUTED, fontsize=ANNOTATION_SIZE)


def style_legend(
    ax: Any,
    loc: str = "upper left",
    ncol: int = 1,
    bbox_to_anchor: tuple[float, float] | None = None,
) -> None:
    legend = ax.legend(loc=loc, frameon=False, ncol=ncol, fontsize=LEGEND_SIZE, bbox_to_anchor=bbox_to_anchor)
    if legend:
        for text in legend.get_texts():
            text.set_color(TEXT)


def style_time_axis(ax: Any, max_ticks: int = 7) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=max_ticks)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.tick_params(axis="x", rotation=0, pad=10)
    ax.margins(x=0.015)


def clean_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_color(BORDER)
    ax.spines["right"].set_linewidth(0.9)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=MUTED, labelsize=TICK_SIZE, length=0, pad=8)


def color_channel_ticks(ax: Any, channels: list[str]) -> None:
    for tick_label, channel in zip(ax.get_yticklabels(), channels):
        tick_label.set_color(channel_color(channel))
        tick_label.set_fontweight("semibold")
        tick_label.set_fontsize(LABEL_SIZE)


def extend_numeric_axis(ax: Any, values: list[float], zero_floor: bool = True) -> None:
    if not values:
        ax.set_xlim(0.0, 1.0)
        return

    min_value = min(values)
    max_value = max(values)
    span = max_value - min_value
    padding = max(span * 0.15, abs(max_value) * 0.12, abs(min_value) * 0.12, 0.08)
    left = 0.0 if zero_floor and min_value >= 0 else min_value - padding
    right = max_value + padding
    if left == right:
        right = left + 1.0
    ax.set_xlim(left, right)


def finish_figure(fig: Any) -> None:
    fig.tight_layout(pad=1.8)


def finish_donut_figure(fig: Any) -> None:
    fig.tight_layout(pad=1.8, rect=(0.0, 0.0, 0.84, 1.0))


def label_hbars(
    ax: Any,
    bars: list[Any],
    values: list[float],
    suffix: str = "",
    decimals: int = 1,
    text_color: str = TEXT,
) -> None:
    if not values:
        return

    max_abs_value = max(abs(value) for value in values)
    offset = max(max_abs_value * 0.02, 0.03)
    for bar, value in zip(bars, values):
        x_position = value + offset if value >= 0 else value - offset
        alignment = "left" if value >= 0 else "right"
        ax.text(
            x_position,
            bar.get_y() + bar.get_height() / 2,
            f"{format_number(value, decimals)}{suffix}",
            va="center",
            ha=alignment,
            color=text_color,
            fontsize=ANNOTATION_SIZE,
            fontweight="semibold",
            clip_on=False,
        )


def donut_autopct(
    values: list[float],
    *,
    min_pct_for_label: float = 7.0,
    value_formatter: Callable[[float], str] | None = None,
) -> Any:
    total = sum(values)

    def formatter(pct: float) -> str:
        if pct < min_pct_for_label or total <= 0:
            return ""
        value = total * pct / 100
        if value_formatter:
            return f"{format_number(pct, 1)}%\n{value_formatter(value)}"
        return f"{format_number(pct, 1)}%"

    return formatter


def style_donut_axis(ax: Any) -> None:
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal")


def ensure_donut_values(values: list[float], labels: list[str], colors: list[str]) -> tuple[list[float], list[str], list[str]]:
    cleaned_values = [max(0.0, float(value)) for value in values]
    if sum(cleaned_values) > 0:
        return cleaned_values, labels, colors
    return [1.0], ["Sin datos"], [INVESTMENT]


def plot_base_incremental_donut(
    sales_summary: dict[str, Any],
    *,
    title: str = "Baseline vs bloque incremental estimado",
    note: str = "Distribucion estimada entre el baseline definido para esta lectura y el bloque incremental de medios.",
    base_label: str = "Baseline",
    incremental_label: str = "Ventas incrementales",
) -> Any:
    raw_values = [
        float(sales_summary.get("base_eur", sales_summary.get("base_organica_eur", sales_summary.get("ventas_base_eur", 0.0)))),
        float(sales_summary.get("incremental_eur", sales_summary.get("ventas_incrementales_totales_eur", sales_summary.get("ventas_incrementales_eur", 0.0)))),
    ]
    values, labels, colors = ensure_donut_values(
        raw_values,
        [base_label, incremental_label],
        [BASE, BRAND],
    )
    total_value = sum(raw_values)

    fig, ax = build_figure((7.5, 4.2), grid_axis="both")
    style_donut_axis(ax)
    wedges, _, autotexts = ax.pie(
        values,
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"width": 0.4, "edgecolor": PANEL, "linewidth": 2.2},
        autopct=donut_autopct(values, min_pct_for_label=6.0, value_formatter=lambda value: format_currency_short(value, 1)),
        pctdistance=0.82,
        textprops={"color": TEXT, "fontsize": 9.2, "fontweight": "semibold"},
    )
    for text in autotexts:
        text.set_color(TEXT)

    ax.text(0.0, 0.08, "Ventas\nmodeladas", ha="center", va="center", color=MUTED, fontsize=11.0, fontweight="semibold")
    ax.text(
        0.0,
        -0.22,
        format_currency_short(total_value, 1) if total_value > 0 else "Sin datos",
        ha="center",
        va="center",
        color=BRAND,
        fontsize=12.0,
        fontweight="bold",
    )
    apply_chart_title(ax, title)
    add_chart_note(ax, note, y=1.01)

    share_values = [
        float(sales_summary.get("base_pct", sales_summary.get("base_organica_pct", sales_summary.get("base_share_pct", 0.0)))),
        float(sales_summary.get("incremental_pct", sales_summary.get("incremental_share_pct", 0.0))),
    ]
    legend_labels = [
        f"{label} | {format_number(share, 1)}% | {format_currency_short(value, 1)}"
        for label, share, value in zip(labels, share_values, raw_values)
    ]
    if labels == ["Sin datos"]:
        legend_labels = ["Sin datos"]
    legend = ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=10.0,
        labelspacing=1.1,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)
    finish_donut_figure(fig)
    return fig


def plot_channel_mix_donut(channel_metrics: list[dict[str, Any]]) -> Any:
    ordered = sorted(channel_metrics, key=lambda row: float(row.get("contribution_pct", 0.0)), reverse=True)
    values, labels, colors = ensure_donut_values(
        [float(row.get("contribution_pct", 0.0)) for row in ordered],
        [channel_label(str(row["channel"])) for row in ordered],
        [channel_color(str(row["channel"])) for row in ordered],
    )

    fig, ax = build_figure((11.2, 6.0), grid_axis="both")
    style_donut_axis(ax)
    wedges, _, autotexts = ax.pie(
        values,
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"width": 0.4, "edgecolor": PANEL, "linewidth": 2.0},
        autopct=donut_autopct(values, min_pct_for_label=7.0),
        pctdistance=0.8,
        textprops={"color": TEXT, "fontsize": 9.2, "fontweight": "semibold"},
    )
    for text in autotexts:
        text.set_color(TEXT)

    ax.text(0.0, 0.06, "Peso\nrelativo", ha="center", va="center", color=MUTED, fontsize=11.0, fontweight="semibold")
    ax.text(0.0, -0.2, "Canales", ha="center", va="center", color=BRAND, fontsize=12.0, fontweight="bold")
    apply_chart_title(ax, "Peso relativo de canales")
    add_chart_note(ax, "Distribucion de la contribucion incremental estimada por canal.", y=1.01)

    legend_labels = [
        f"{channel_label(str(row['channel']))} | {format_number(float(row.get('contribution_pct', 0.0)), 1)}%"
        for row in ordered
    ]
    if labels == ["Sin datos"]:
        legend_labels = ["Sin datos"]
    legend = ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=10.0,
        labelspacing=1.05,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)
    finish_donut_figure(fig)
    return fig


def plot_channel_roi_relative_donut(channel_metrics: list[dict[str, Any]]) -> Any:
    ordered = sorted(channel_metrics, key=lambda row: float(row.get("roi_margin_relative_pct", 0.0)), reverse=True)
    values, labels, colors = ensure_donut_values(
        [float(row.get("roi_margin_relative_pct", 0.0)) for row in ordered],
        [channel_label(str(row["channel"])) for row in ordered],
        [channel_color(str(row["channel"])) for row in ordered],
    )

    fig, ax = build_figure((11.2, 6.0), grid_axis="both")
    style_donut_axis(ax)
    wedges, _, autotexts = ax.pie(
        values,
        startangle=90,
        counterclock=False,
        colors=colors,
        wedgeprops={"width": 0.4, "edgecolor": PANEL, "linewidth": 2.0},
        autopct=donut_autopct(values, min_pct_for_label=7.0),
        pctdistance=0.8,
        textprops={"color": TEXT, "fontsize": 9.2, "fontweight": "semibold"},
    )
    for text in autotexts:
        text.set_color(TEXT)

    ax.text(0.0, 0.08, "ROI\najustado", ha="center", va="center", color=MUTED, fontsize=11.0, fontweight="semibold")
    ax.text(0.0, -0.2, "Relativo", ha="center", va="center", color=ACCENT, fontsize=12.0, fontweight="bold")
    apply_chart_title(ax, "Distribucion relativa del ROI ajustado por canal")
    add_chart_note(ax, "Visualiza la eficiencia relativa entre canales tras normalizar el ROI ajustado.", y=1.01)

    legend_labels = [
        f"{channel_label(str(row['channel']))} | {format_number(float(row.get('roi_margin_relative_pct', 0.0)), 1)}% | ROI {format_number(float(row.get('roi_margin', 0.0)), 2)}x"
        for row in ordered
    ]
    if labels == ["Sin datos"]:
        legend_labels = ["Sin datos"]
    legend = ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=10.0,
        labelspacing=1.05,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)
    finish_donut_figure(fig)
    return fig


def plot_real_vs_predicted(rows: list[dict[str, Any]]) -> Any:
    x_values = [parse_week(row["semana_inicio"]) for row in rows]
    real_values = [float(row.get("ventas_reales", 0.0)) for row in rows]
    predicted_values = [float(row.get("ventas_predichas", 0.0)) for row in rows]

    fig, ax = build_figure((13.8, 5.8))
    ax.plot(
        x_values,
        real_values,
        label="Ventas reales",
        linewidth=3.6,
        color=BRAND,
        solid_capstyle="round",
    )
    ax.plot(
        x_values,
        predicted_values,
        label="Prediccion del modelo",
        linewidth=3.1,
        color=ACCENT,
        linestyle=(0, (7, 4)),
        solid_capstyle="round",
    )
    apply_chart_title(ax, "Seguimiento semanal: ventas reales vs prediccion del modelo")
    add_chart_note(ax, "Cuanto mas cerca discurren ambas lineas, mejor sigue el modelo la serie observada.")
    apply_axis_labels(ax, x_label="Semana", y_label="Ventas semanales (EUR)")
    ax.yaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_time_axis(ax, max_ticks=7)
    style_legend(ax, loc="upper left", ncol=2)
    finish_figure(fig)
    return fig


def plot_actual_vs_predicted_scatter(rows: list[dict[str, Any]]) -> Any:
    actual = [float(row.get("ventas_reales", 0.0)) for row in rows]
    predicted = [float(row.get("ventas_predichas", 0.0)) for row in rows]
    reference_max = max(actual + predicted) if actual or predicted else 1.0
    chart_limit = max(reference_max * 1.05, 1.0)

    fig, ax = build_figure((7.6, 5.9), grid_axis="both")
    ax.scatter(actual, predicted, s=88, alpha=0.8, color=SUCCESS, edgecolor=PANEL, linewidth=1.1)
    ax.plot([0.0, reference_max], [0.0, reference_max], color=ACCENT, linewidth=2.2, linestyle=(0, (5, 4)))
    apply_chart_title(ax, "Coherencia del ajuste: real vs predicho por observacion")
    add_chart_note(ax, "La diagonal marca el ajuste perfecto: cuanto mas cerca quedan los puntos, mejor.")
    apply_axis_labels(ax, x_label="Ventas reales (EUR)", y_label="Ventas predichas (EUR)")
    ax.xaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.yaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlim(0.0, chart_limit)
    ax.set_ylim(0.0, chart_limit)
    finish_figure(fig)
    return fig


def plot_channel_contribution(channel_metrics: list[dict[str, Any]]) -> Any:
    ordered = sorted(channel_metrics, key=lambda row: float(row.get("contribution_pct", 0.0)), reverse=True)
    labels = [channel_label(str(row["channel"])) for row in ordered]
    values = [float(row.get("contribution_pct", 0.0)) for row in ordered]
    edge_colors = [channel_color(str(row["channel"])) for row in ordered]
    height = max(5.8, len(labels) * 0.82)

    fig, ax = build_figure((11.8, height), grid_axis="x")
    bars = ax.barh(labels, values, color=BRAND, edgecolor=edge_colors, linewidth=2.0, height=0.62)
    ax.invert_yaxis()
    color_channel_ticks(ax, [str(row["channel"]) for row in ordered])
    apply_chart_title(ax, "Contribucion incremental estimada por canal")
    add_chart_note(ax, "Ordenado de mayor a menor para identificar en segundos que canales explican mas ventas.")
    apply_axis_labels(ax, x_label="Participacion en la contribucion incremental")
    ax.xaxis.set_major_formatter(FuncFormatter(pct_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    extend_numeric_axis(ax, values)
    label_hbars(ax, list(bars), values, suffix="%", decimals=1)
    finish_figure(fig)
    return fig


def plot_channel_roi(channel_metrics: list[dict[str, Any]]) -> Any:
    ordered = sorted(channel_metrics, key=lambda row: float(row.get("roi", 0.0)), reverse=True)
    labels = [channel_label(str(row["channel"])) for row in ordered]
    values = [float(row.get("roi", 0.0)) for row in ordered]
    edge_colors = [channel_color(str(row["channel"])) for row in ordered]
    height = max(5.8, len(labels) * 0.82)

    fig, ax = build_figure((11.8, height), grid_axis="x")
    bars = ax.barh(labels, values, color=ACCENT, edgecolor=edge_colors, linewidth=2.0, height=0.62)
    ax.invert_yaxis()
    color_channel_ticks(ax, [str(row["channel"]) for row in ordered])
    apply_chart_title(ax, "ROI estimado por canal")
    add_chart_note(ax, "El valor indica cuantas ventas incrementales estima el modelo por cada EUR invertido.")
    apply_axis_labels(ax, x_label="Retorno estimado por EUR invertido")
    ax.xaxis.set_major_formatter(FuncFormatter(roi_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    extend_numeric_axis(ax, values)
    label_hbars(ax, list(bars), values, suffix="x", decimals=2)
    finish_figure(fig)
    return fig


def plot_spend_vs_contribution(
    channel_metrics: list[dict[str, Any]],
    highlight_channel: str | None = None,
) -> Any:
    fig, ax = build_figure((10.8, 6.2), grid_axis="both")
    spend_values = [float(row.get("spend_pct", 0.0)) for row in channel_metrics]
    contribution_values = [float(row.get("contribution_pct", 0.0)) for row in channel_metrics]

    for row in channel_metrics:
        channel = str(row["channel"])
        spend_pct = float(row.get("spend_pct", 0.0))
        contribution_pct = float(row.get("contribution_pct", 0.0))
        investment = float(row.get("investment_eur", 0.0))
        is_highlighted = highlight_channel is None or highlight_channel == channel
        alpha = 0.96 if is_highlighted else 0.32
        edge_width = 2.0 if highlight_channel == channel else 1.0
        size = min(950.0, max(240.0, investment / 35_000.0))
        ax.scatter(
            spend_pct,
            contribution_pct,
            s=size,
            color=channel_color(channel),
            alpha=alpha,
            edgecolor=PANEL,
            linewidth=edge_width,
        )
        ax.annotate(
            channel_label(channel),
            (spend_pct, contribution_pct),
            xytext=(10, 10),
            textcoords="offset points",
            fontsize=9.2,
            color=TEXT,
            alpha=alpha,
            bbox={"boxstyle": "round,pad=0.24", "facecolor": PANEL, "edgecolor": BORDER, "alpha": 0.92},
        )

    diagonal_limit = max(spend_values + contribution_values + [1.0])
    chart_limit = diagonal_limit * 1.14
    ax.plot(
        [0.0, diagonal_limit],
        [0.0, diagonal_limit],
        linestyle=(0, (4, 4)),
        color=MUTED,
        linewidth=1.6,
        alpha=0.9,
    )
    ax.text(diagonal_limit * 0.98, diagonal_limit * 0.9, "Equilibrio spend = contribution", color=MUTED, fontsize=9.4, ha="right")
    apply_chart_title(ax, "Peso de gasto vs peso de contribucion por canal")
    add_chart_note(ax, "Por encima de la diagonal, el canal aporta mas de lo que pesa en inversion.")
    apply_axis_labels(ax, x_label="Share of spend", y_label="Share of contribution")
    ax.xaxis.set_major_formatter(FuncFormatter(pct_axis))
    ax.yaxis.set_major_formatter(FuncFormatter(pct_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlim(0.0, chart_limit)
    ax.set_ylim(0.0, chart_limit)
    finish_figure(fig)
    return fig


def plot_base_vs_incremental_totals(sales_summary: dict[str, Any]) -> Any:
    labels = ["Ventas modeladas"]
    base_value = float(sales_summary.get("ventas_base_eur", 0.0))
    incremental_value = float(sales_summary.get("ventas_incrementales_eur", 0.0))
    total_value = base_value + incremental_value

    fig, ax = build_figure((9.8, 4.3), grid_axis="x")
    ax.barh(labels, [base_value], color=BASE, label="Baseline neutral", height=0.62)
    ax.barh(labels, [incremental_value], left=[base_value], color=BRAND, label="Incremental estimado", height=0.62)
    apply_chart_title(ax, "Ventas modeladas: baseline neutral del modelo vs incremental")
    add_chart_note(ax, "La barra separa el baseline tecnico definido en la app y el bloque incremental estimado.")
    apply_axis_labels(ax, x_label="Ventas modeladas (EUR)")
    ax.xaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.text(
        base_value / 2,
        0,
        f"Baseline\n{format_currency_short(base_value, 1)}",
        ha="center",
        va="center",
        color="#20312F",
        fontsize=10,
        fontweight="bold",
    )
    ax.text(
        base_value + incremental_value / 2,
        0,
        f"Incremental\n{format_currency_short(incremental_value, 1)}",
        ha="center",
        va="center",
        color="white",
        fontsize=10,
        fontweight="bold",
    )
    ax.text(total_value, 0.24, f"Total {format_currency_short(total_value, 1)}", color=TEXT, fontsize=10, fontweight="bold", clip_on=False)
    extend_numeric_axis(ax, [total_value])
    style_legend(ax, loc="lower right")
    finish_figure(fig)
    return fig


def plot_media_coefficients(channel_metrics: list[dict[str, Any]]) -> Any:
    ordered = sorted(channel_metrics, key=lambda row: float(row.get("coefficient_raw_feature_scale", 0.0)), reverse=True)
    labels = [channel_label(str(row["channel"])) for row in ordered]
    values = [float(row.get("coefficient_raw_feature_scale", 0.0)) for row in ordered]
    edge_colors = [channel_color(str(row["channel"])) for row in ordered]
    height = max(5.8, len(labels) * 0.82)

    fig, ax = build_figure((9.8, height), grid_axis="x")
    bars = ax.barh(labels, values, color=BRAND, edgecolor=edge_colors, linewidth=2.0, height=0.62)
    ax.invert_yaxis()
    color_channel_ticks(ax, [str(row["channel"]) for row in ordered])
    ax.axvline(0.0, color=MUTED, linewidth=1.1)
    apply_chart_title(ax, "Coeficientes raw de medios en la ecuacion actual")
    add_chart_note(ax, "Sirve para comparar la pendiente estimada de cada canal sobre la transformacion log(1 + inversion).")
    apply_axis_labels(ax, x_label="Coeficiente sobre log(1 + inversion)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    extend_numeric_axis(ax, values, zero_floor=False)
    label_hbars(ax, list(bars), values, decimals=4)
    finish_figure(fig)
    return fig


def plot_beta_reference(beta_summary: dict[str, Any]) -> Any:
    labels = [
        "Beta 0\n(referencia)",
        "Baseline neutral\npor observacion",
        "Prediccion media\npor observacion",
    ]
    values = [
        float(beta_summary.get("beta0_reference_sales_eur", 0.0)),
        float(beta_summary.get("avg_base_sales_per_observation_eur", 0.0)),
        float(beta_summary.get("avg_predicted_sales_per_observation_eur", 0.0)),
    ]
    colors = [INVESTMENT, BASE, BRAND]

    fig, ax = build_figure((8.6, 4.9))
    bars = ax.bar(labels, values, color=colors, width=0.6, edgecolor=BORDER, linewidth=1.0)
    apply_chart_title(ax, "Beta 0 y referencias de ventas por observacion")
    add_chart_note(ax, "Comparacion ejecutiva entre el intercepto de referencia, el baseline neutral y la prediccion media.")
    apply_axis_labels(ax, y_label="EUR por observacion")
    ax.yaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    upper_limit = max(max(values) * 1.18, 1.0) if values else 1.0
    ax.set_ylim(0.0, upper_limit)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + upper_limit * 0.02,
            format_currency_short(value, 1),
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=10,
            fontweight="semibold",
        )
    finish_figure(fig)
    return fig


def plot_channel_history(rows: list[dict[str, Any]], channel: str) -> Any:
    x_values = [parse_week(row["semana_inicio"]) for row in rows]
    y_values = [float(row.get("inversion", 0.0)) for row in rows]

    fig, ax = build_figure((12.2, 5.2))
    line_color = channel_color(channel)
    ax.plot(x_values, y_values, linewidth=3.3, color=line_color, solid_capstyle="round")
    ax.fill_between(x_values, y_values, color=line_color, alpha=0.12)
    if x_values and y_values:
        ax.scatter([x_values[-1]], [y_values[-1]], color=line_color, s=70, edgecolor=PANEL, linewidth=1.1, zorder=5)
    apply_chart_title(ax, f"Evolucion semanal de inversion - {channel_label(channel)}")
    add_chart_note(ax, "Serie historica agregada del canal para leer tendencia, picos y estabilidad temporal.")
    apply_axis_labels(ax, x_label="Semana", y_label="Inversion semanal (EUR)")
    ax.yaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_time_axis(ax, max_ticks=7)
    finish_figure(fig)
    return fig


def plot_saturation_curve(
    curve_data: dict[str, Any],
    channel: str,
) -> Any:
    points = curve_data.get("points", [])
    x_values = [float(point.get("investment_eur", 0.0)) for point in points]
    response_values = [float(point.get("response_index", 0.0)) for point in points]

    fig, ax = build_figure((12.2, 5.6))
    line_color = channel_color(channel)
    ax.plot(x_values, response_values, color=line_color, linewidth=3.5, solid_capstyle="round")
    ax.fill_between(x_values, response_values, color=line_color, alpha=0.1)

    avg_x = float(curve_data.get("average_investment_eur", 0.0))
    avg_y = float(curve_data.get("average_response_index", 0.0))
    max_x = float(curve_data.get("max_observed_investment_eur", 0.0))
    max_y = float(curve_data.get("max_observed_response_index", 0.0))
    ax.axvline(avg_x, color=ACCENT, linewidth=1.1, linestyle=(0, (4, 4)), alpha=0.45)
    ax.axvline(max_x, color=BRAND, linewidth=1.1, linestyle=(0, (4, 4)), alpha=0.3)
    ax.scatter([avg_x, max_x], [avg_y, max_y], color=[ACCENT, BRAND], s=[110, 110], edgecolor=PANEL, linewidth=1.2, zorder=5)
    ax.annotate(
        "Promedio observado",
        (avg_x, avg_y),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=9.3,
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": PANEL, "edgecolor": BORDER},
        arrowprops={"arrowstyle": "-", "color": ACCENT, "lw": 1.0},
    )
    ax.annotate(
        "Maximo observado",
        (max_x, max_y),
        xytext=(-92, 16),
        textcoords="offset points",
        fontsize=9.3,
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": PANEL, "edgecolor": BORDER},
        arrowprops={"arrowstyle": "-", "color": BRAND, "lw": 1.0},
    )
    apply_chart_title(ax, f"Curva orientativa de rendimientos decrecientes - {channel_label(channel)}")
    add_chart_note(ax, "Eje X: inversion semanal orientativa. Eje Y: indice visual de respuesta para explicar saturacion.")
    apply_axis_labels(ax, x_label="Inversion semanal orientativa (EUR)", y_label="Indice de respuesta orientativo (0-100)")
    ax.xaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    max_xlim = max(max(x_values) * 1.05, 1.0) if x_values else 1.0
    ax.set_xlim(0.0, max_xlim)
    ax.set_ylim(0.0, 108.0)
    finish_figure(fig)
    return fig


def plot_yearly_benefits(rows: list[dict[str, Any]]) -> Any:
    labels = [str(row["year"]) for row in rows]
    investment_values = [float(row.get("investment_eur", 0.0)) for row in rows]
    contribution_values = [float(row.get("incremental_sales_eur", 0.0)) for row in rows]
    roi_values = [float(row.get("roi", 0.0)) for row in rows]
    positions = list(range(len(labels)))

    fig, ax = build_figure((12.2, 5.4))
    ax.bar([pos - 0.2 for pos in positions], investment_values, width=0.38, color=INVESTMENT, label="Inversion")
    ax.bar([pos + 0.2 for pos in positions], contribution_values, width=0.38, color=BRAND, label="Contribucion estimada")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    apply_chart_title(ax, "Inversion y contribucion estimada por ano")
    add_chart_note(ax, "La linea naranja resume el ROI estimado anual para localizar rapidamente los mejores anos.")
    apply_axis_labels(ax, x_label="Ano", y_label="EUR")
    ax.yaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_legend(ax, loc="upper left")

    ax2 = ax.twinx()
    ax2.plot(positions, roi_values, color=ACCENT, linewidth=2.8, marker="o", markersize=7)
    ax2.set_ylabel("ROI estimado", color=MUTED, fontsize=LABEL_SIZE, labelpad=12)
    ax2.tick_params(colors=MUTED, labelsize=TICK_SIZE, length=0, pad=8)
    ax2.yaxis.set_major_formatter(FuncFormatter(roi_axis))
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=5))
    clean_axis(ax2)
    ax2.grid(False)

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


def plot_annual_base_incremental(rows: list[dict[str, Any]]) -> Any:
    labels = [str(row["year"]) for row in rows]
    base_values = [float(row.get("base_sales_eur", 0.0)) for row in rows]
    incremental_values = [float(row.get("incremental_sales_eur", 0.0)) for row in rows]
    totals = [base + incremental for base, incremental in zip(base_values, incremental_values)]
    positions = list(range(len(labels)))

    fig, ax = build_figure((12.2, 5.4))
    ax.bar(positions, base_values, color=BASE, label="Baseline neutral", width=0.62)
    ax.bar(positions, incremental_values, bottom=base_values, color=BRAND, label="Incremental estimado", width=0.62)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    apply_chart_title(ax, "Ventas modeladas por ano: baseline neutral vs incremental")
    add_chart_note(ax, "Cada barra separa el baseline tecnico definido en la app y el bloque incremental estimado.")
    apply_axis_labels(ax, x_label="Ano", y_label="EUR")
    ax.yaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    style_legend(ax, loc="upper left")

    axis_top = max(totals) * 1.14 if totals else 1.0
    ax.set_ylim(0.0, axis_top)
    for position, total in zip(positions, totals):
        ax.text(position, total + axis_top * 0.015, format_currency_short(total, 1), ha="center", va="bottom", color=TEXT, fontsize=9.6, fontweight="semibold")

    finish_figure(fig)
    return fig


def plot_simulator_comparison(
    rows: list[dict[str, Any]],
    current_key: str,
    new_key: str,
    title: str,
    x_label: str,
) -> Any:
    labels = [channel_label(str(row["channel"])) for row in rows]
    channels = [str(row["channel"]) for row in rows]
    current_values = [float(row.get(current_key, 0.0)) for row in rows]
    new_values = [float(row.get(new_key, 0.0)) for row in rows]
    edge_colors = [channel_color(channel) for channel in channels]
    positions = list(range(len(labels)))
    height = max(5.9, len(labels) * 0.84)

    fig, ax = build_figure((12.0, height), grid_axis="x")
    current_bars = ax.barh(
        [pos - 0.2 for pos in positions],
        current_values,
        height=0.34,
        label="Actual",
        color=INVESTMENT,
        edgecolor=edge_colors,
        linewidth=1.8,
    )
    new_bars = ax.barh(
        [pos + 0.2 for pos in positions],
        new_values,
        height=0.34,
        label="Nuevo escenario",
        color=BRAND,
        edgecolor=edge_colors,
        linewidth=1.8,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    color_channel_ticks(ax, channels)
    ax.invert_yaxis()
    apply_chart_title(ax, title)
    add_chart_note(ax, "Gris = mix actual. Verde = escenario propuesto. La separacion visual facilita la comparacion inmediata.")
    apply_axis_labels(ax, x_label=x_label)
    ax.xaxis.set_major_formatter(FuncFormatter(euro_axis))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    extend_numeric_axis(ax, current_values + new_values)
    label_hbars(ax, list(current_bars), current_values, text_color=MUTED)
    label_hbars(ax, list(new_bars), new_values, text_color=BRAND)
    style_legend(ax, loc="lower right", ncol=2)
    finish_figure(fig)
    return fig
