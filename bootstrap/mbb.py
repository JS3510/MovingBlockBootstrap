from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from config import SimConfig
from utils.logger import ensure_ticker_logger


def moving_block_bootstrap(
    monthly_returns: np.ndarray,
    block_length: int,
    horizon_months: int,
    n_simulations: int,
    mu_annual_override: float | str,
    random_seed: int,
) -> np.ndarray:
    """Run standard moving block bootstrap as in Kunsch (1989) over monthly returns."""

    series = np.asarray(monthly_returns, dtype=float)
    series = series[np.isfinite(series)]
    if series.size < block_length:
        raise ValueError("Not enough observations to form at least one overlapping block.")

    if isinstance(mu_annual_override, (float, int)):
        r_bar = float(series.mean())
        working_series = series - r_bar
        mu_monthly = float(mu_annual_override) / 12.0
    elif mu_annual_override == "historical":
        working_series = series
        mu_monthly = 0.0
    else:
        raise ValueError(f"Unsupported mu_annual_override={mu_annual_override!r}")

    blocks = np.array([working_series[i : i + block_length] for i in range(series.size - block_length + 1)], dtype=float)
    rng = np.random.default_rng(random_seed)
    annual_returns = np.empty(n_simulations, dtype=float)

    blocks_needed = int(np.ceil(horizon_months / block_length))
    for index in range(n_simulations):
        chosen_indices = rng.integers(0, len(blocks), size=blocks_needed)
        sampled_path = blocks[chosen_indices].reshape(-1)[:horizon_months]
        if isinstance(mu_annual_override, (float, int)):
            sampled_path = sampled_path + mu_monthly
        annual_returns[index] = float(np.prod(1.0 + sampled_path) - 1.0)

    return annual_returns


def run_all_simulations(
    cfg: SimConfig,
    monthly_data: dict[str, pd.DataFrame],
    logger: logging.Logger,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run the configured simulations for each ticker, period, and block-length combination."""

    results: dict[str, dict[str, dict[str, Any]]] = {}
    resolved_periods = cfg.resolve_periods()

    for ticker, frame in monthly_data.items():
        ensure_ticker_logger(logger, ticker)
        ticker_results: dict[str, dict[str, Any]] = {}
        actual_data_start_ts = pd.Timestamp(frame["date"].min()).to_period("M").to_timestamp(how="start")
        actual_data_end_ts = pd.Timestamp(frame["date"].max()).to_period("M").to_timestamp(how="start")
        actual_start = actual_data_start_ts.strftime("%Y-%m")
        actual_end = actual_data_end_ts.strftime("%Y-%m")

        for period_name, (period_start, period_end) in resolved_periods.items():
            requested_start = pd.Period(period_start, freq="M").to_timestamp(how="start")
            requested_end = pd.Period(period_end, freq="M").to_timestamp(how="start")
            effective_start_ts = max(requested_start, actual_data_start_ts)
            effective_start = effective_start_ts.strftime("%Y-%m")
            max_block_length = max(cfg.BLOCK_LENGTHS[period_name])
            adjusted_start = effective_start_ts > requested_start
            period_frame = frame[
                (frame["date"] >= effective_start_ts)
                & (frame["date"] <= requested_end)
            ].copy()
            usable_observations = int(period_frame["monthly_return"].dropna().shape[0])
            enough_after_adjustment = usable_observations >= (2 * max_block_length)
            covers_end = (not period_frame.empty) and (
                pd.Timestamp(period_frame["date"].max()).to_period("M").to_timestamp(how="start") >= requested_end
            )

            period_payload: dict[str, Any] = {
                "start": effective_start,
                "end": period_end,
                "requested_start": period_start,
                "actual_data_start": actual_start,
                "actual_data_end": actual_end,
                "start_adjusted": adjusted_start,
                "mu_annual_override": cfg.mu_annual_override[period_name],
                "status": "ok",
                "message": "",
                "usable_observations": usable_observations,
                "block_results": {},
            }

            if adjusted_start:
                logger.warning(
                    "%s | %s: requested start %s, adjusted to %s due to insufficient history.",
                    ticker,
                    period_name,
                    period_start,
                    effective_start,
                )

            if not covers_end:
                period_payload["status"] = "insufficient_data"
                period_payload["message"] = "Insufficient data for this period"
                logger.warning("%s | %s | insufficient data, skipping period", ticker, period_name)
                ticker_results[period_name] = period_payload
                continue

            if not enough_after_adjustment:
                period_payload["status"] = "insufficient_after_adjustment"
                period_payload["message"] = "Insufficient data after adjustment — period skipped"
                logger.error(
                    "%s | %s | insufficient data after adjustment: %s usable months, requires at least %s",
                    ticker,
                    period_name,
                    usable_observations,
                    2 * max_block_length,
                )
                ticker_results[period_name] = period_payload
                continue

            returns = period_frame["monthly_return"].dropna().to_numpy(dtype=float)
            for block_length in cfg.BLOCK_LENGTHS[period_name]:
                simulated = moving_block_bootstrap(
                    monthly_returns=returns,
                    block_length=block_length,
                    horizon_months=cfg.horizon_months,
                    n_simulations=cfg.n_simulations,
                    mu_annual_override=cfg.mu_annual_override[period_name],
                    random_seed=cfg.random_seed + block_length,
                )
                logger.info("%s | %s | block=%s | simulation completed", ticker, period_name, block_length)
                period_payload["block_results"][block_length] = {
                    "annual_returns": simulated,
                    "observations": int(returns.shape[0]),
                }

            ticker_results[period_name] = period_payload

        results[ticker] = ticker_results

    return results
