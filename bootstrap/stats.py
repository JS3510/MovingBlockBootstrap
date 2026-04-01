from __future__ import annotations

from typing import Any

import numpy as np

from config import SimConfig


def compute_var(simulated_returns: np.ndarray, alpha: float) -> float:
    """Compute VaR as the alpha-quantile of simulated annual returns."""

    return float(np.percentile(simulated_returns, alpha * 100.0))


def compute_cvar(simulated_returns: np.ndarray, alpha: float) -> float:
    """Compute CVaR as the mean of returns at or below the VaR threshold."""

    var_value = compute_var(simulated_returns, alpha)
    tail = simulated_returns[simulated_returns <= var_value]
    return float(tail.mean()) if tail.size else float(var_value)


def compute_implied_weight(acceptable_annual_loss: float, var_value: float) -> float | None:
    """Compute implied maximum weight, guarding against division by near-zero VaR."""

    denominator = abs(var_value)
    if denominator < 1e-6:
        return None
    return float(acceptable_annual_loss / denominator)


def compute_all_stats(
    cfg: SimConfig,
    simulation_results: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Convert raw simulation outputs into VaR, CVaR, and implied-weight summary tables."""

    stats: dict[str, dict[str, dict[str, Any]]] = {}

    for ticker, ticker_payload in simulation_results.items():
        ticker_stats: dict[str, dict[str, Any]] = {}
        for period_name, period_payload in ticker_payload.items():
            period_stats: dict[str, Any] = {
                "start": period_payload["start"],
                "end": period_payload["end"],
                "requested_start": period_payload["requested_start"],
                "actual_data_start": period_payload["actual_data_start"],
                "actual_data_end": period_payload["actual_data_end"],
                "start_adjusted": period_payload["start_adjusted"],
                "status": period_payload["status"],
                "message": period_payload["message"],
                "mu_annual_override": period_payload["mu_annual_override"],
                "block_rows": [],
            }
            if period_payload["status"] != "ok":
                ticker_stats[period_name] = period_stats
                continue

            for block_length, block_payload in period_payload["block_results"].items():
                annual_returns = block_payload["annual_returns"]
                row: dict[str, Any] = {
                    "block_length": block_length,
                    "metrics": {},
                }
                for alpha in cfg.confidence_levels:
                    var_value = compute_var(annual_returns, alpha)
                    cvar_value = compute_cvar(annual_returns, alpha)
                    implied_weight = compute_implied_weight(cfg.acceptable_annual_loss, var_value)
                    row["metrics"][alpha] = {
                        "var": var_value,
                        "cvar": cvar_value,
                        "implied_weight": implied_weight,
                    }
                period_stats["block_rows"].append(row)
            ticker_stats[period_name] = period_stats
        stats[ticker] = ticker_stats

    return stats
