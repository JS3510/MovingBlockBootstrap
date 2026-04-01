from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import SimConfig
from data.downloader import (
    build_download_context,
    cache_file_path,
    close_download_context,
    download_monthly_bars,
    write_cache,
)
from utils.logger import ensure_ticker_logger


def load_or_download_all(cfg: SimConfig, logger: logging.Logger) -> dict[str, pd.DataFrame]:
    """Load cached monthly data for all tickers, downloading only the missing or incomplete series."""

    Path("cache").mkdir(parents=True, exist_ok=True)
    monthly_data: dict[str, pd.DataFrame] = {}
    tickers_to_download: list[str] = []
    resolved_periods = cfg.resolve_periods()

    for ticker in cfg.tickers:
        ensure_ticker_logger(logger, ticker)
        cache_path = cache_file_path(ticker, cfg)
        if cfg.RE_DOWNLOAD_BARS:
            logger.info("%s | Force re-download enabled; ignoring cache at %s", ticker, cache_path)
            tickers_to_download.append(ticker)
            continue

        if not cache_path.exists():
            logger.info("%s | Cache miss: %s not found", ticker, cache_path)
            tickers_to_download.append(ticker)
            continue

        cached = _read_cache(cache_path, cfg)
        if _covers_required_range(cached, resolved_periods):
            logger.info("%s | Using cached data from %s", ticker, cache_path)
            monthly_data[ticker] = cached
        else:
            logger.info("%s | Cache exists but coverage is incomplete; re-downloading", ticker)
            tickers_to_download.append(ticker)

    if tickers_to_download:
        context = build_download_context(cfg, logger)
        try:
            for ticker in tickers_to_download:
                downloaded = download_monthly_bars(cfg, context, ticker, logger)
                cache_path = write_cache(downloaded, ticker, cfg)
                logger.info("%s | Saved monthly cache to %s", ticker, cache_path)
                monthly_data[ticker] = downloaded
        finally:
            close_download_context(context)

    for ticker, frame in list(monthly_data.items()):
        monthly_data[ticker] = _prepare_monthly_frame(frame)
    return monthly_data


def _read_cache(cache_path: Path, cfg: SimConfig) -> pd.DataFrame:
    if cfg.data_format.lower() == "csv":
        frame = pd.read_csv(cache_path, parse_dates=["date"])
    else:
        frame = pd.read_parquet(cache_path)
    return _prepare_monthly_frame(frame)


def _prepare_monthly_frame(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    prepared["date"] = pd.to_datetime(prepared["date"]).dt.to_period("M").dt.to_timestamp(how="start")
    prepared = prepared.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)
    prepared["monthly_return"] = pd.to_numeric(prepared["monthly_return"], errors="coerce") if "monthly_return" in prepared.columns else prepared["close"].pct_change()
    return prepared


def _covers_required_range(frame: pd.DataFrame, resolved_periods: dict[str, tuple[str, str]]) -> bool:
    if frame.empty:
        return False
    earliest_required = min(pd.Period(start, freq="M") for start, _ in resolved_periods.values()).to_timestamp(how="start")
    latest_required = pd.Period(pd.Timestamp.today(), freq="M").to_timestamp(how="start")
    actual_min = pd.Timestamp(frame["date"].min()).to_period("M").to_timestamp(how="start")
    actual_max = pd.Timestamp(frame["date"].max()).to_period("M").to_timestamp(how="start")
    return actual_min <= earliest_required and actual_max >= latest_required
