"""Budget reallocation simulator for the Streamlit MMM app."""

from __future__ import annotations

from typing import Any

from src.app.metrics import safe_float


DEFAULT_TARGET_BUDGET = 12_000_000.0


def current_mix_summary(channel_metrics: list[dict[str, Any]]) -> dict[str, float]:
    budget = sum(safe_float(row.get("investment_eur")) for row in channel_metrics)
    contribution = sum(safe_float(row.get("contribution_eur")) for row in channel_metrics)
    benefit = contribution - budget
    roi = contribution / budget if budget else 0.0
    return {
        "budget_eur": budget,
        "contribution_eur": contribution,
        "benefit_eur": benefit,
        "roi": roi,
    }


def default_weight_inputs(channel_metrics: list[dict[str, Any]]) -> dict[str, float]:
    return {
        str(row["channel"]): safe_float(row.get("spend_pct"))
        for row in channel_metrics
    }


def normalize_weights(
    channel_metrics: list[dict[str, Any]],
    weight_inputs: dict[str, Any],
) -> dict[str, float]:
    defaults = default_weight_inputs(channel_metrics)
    cleaned = {}

    for row in channel_metrics:
        channel = str(row["channel"])
        cleaned[channel] = max(0.0, safe_float(weight_inputs.get(channel, defaults[channel])))

    total_weight = sum(cleaned.values())
    if total_weight <= 0:
        return defaults

    return {
        channel: (weight / total_weight * 100)
        for channel, weight in cleaned.items()
    }


def simulate_linear_reallocation(
    channel_metrics: list[dict[str, Any]],
    target_budget: Any,
    weight_inputs: dict[str, Any],
) -> dict[str, Any]:
    current_summary = current_mix_summary(channel_metrics)
    target_budget_value = max(0.0, safe_float(target_budget))
    new_mix_pct = normalize_weights(channel_metrics, weight_inputs)

    rows = []
    for row in channel_metrics:
        channel = str(row["channel"])
        current_investment = safe_float(row.get("investment_eur"))
        current_spend_pct = safe_float(row.get("spend_pct"))
        current_contribution = safe_float(row.get("contribution_eur"))
        current_roi = safe_float(row.get("roi"))
        current_benefit = current_contribution - current_investment

        new_spend_pct = new_mix_pct.get(channel, 0.0)
        new_investment = target_budget_value * new_spend_pct / 100
        new_contribution = current_roi * new_investment
        new_benefit = new_contribution - new_investment
        new_roi = new_contribution / new_investment if new_investment else 0.0

        rows.append(
            {
                "channel": channel,
                "weight_input": max(0.0, safe_float(weight_inputs.get(channel, current_spend_pct))),
                "current_investment_eur": current_investment,
                "new_investment_eur": new_investment,
                "current_spend_pct": current_spend_pct,
                "new_spend_pct": new_spend_pct,
                "current_contribution_eur": current_contribution,
                "new_contribution_eur": new_contribution,
                "current_roi": current_roi,
                "new_roi": new_roi,
                "current_benefit_eur": current_benefit,
                "new_benefit_eur": new_benefit,
            }
        )

    scenario_summary = {
        "budget_eur": sum(row["new_investment_eur"] for row in rows),
        "contribution_eur": sum(row["new_contribution_eur"] for row in rows),
        "benefit_eur": sum(row["new_benefit_eur"] for row in rows),
    }
    scenario_summary["roi"] = (
        scenario_summary["contribution_eur"] / scenario_summary["budget_eur"]
        if scenario_summary["budget_eur"]
        else 0.0
    )

    deltas = {
        "budget_eur": scenario_summary["budget_eur"] - current_summary["budget_eur"],
        "contribution_eur": scenario_summary["contribution_eur"] - current_summary["contribution_eur"],
        "benefit_eur": scenario_summary["benefit_eur"] - current_summary["benefit_eur"],
        "roi": scenario_summary["roi"] - current_summary["roi"],
    }

    return {
        "current_summary": current_summary,
        "scenario_summary": scenario_summary,
        "deltas": deltas,
        "rows": rows,
        "normalized_mix_pct": new_mix_pct,
    }
