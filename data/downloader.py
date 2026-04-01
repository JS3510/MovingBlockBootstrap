from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from ib_async import Contract, IB, Stock

from config import SimConfig
from utils.logger import ensure_ticker_logger

HOST = "127.0.0.1"
PORT = 7496
CLIENT_ID = 123
EXCHANGE = "SMART"
CURRENCY = "USD"


class IBBroker:
    """Thin IBKR broker wrapper reused from the reference project connection style."""

    def __init__(self, host: str, port: int, client_id: int) -> None:
        self.host = host
        self.port = port
        self.client_id = client_id
        self.ib = IB()

    def connect(self) -> None:
        """Open an IBKR session if one is not already active."""

        if not self.ib.isConnected():
            self.ib.connect(self.host, self.port, clientId=self.client_id)

    def disconnect(self) -> None:
        """Close the IBKR session when work is complete."""

        if self.ib.isConnected():
            self.ib.disconnect()

    def qualify(self, contract: Contract) -> Contract:
        """Qualify an IBKR contract before requesting data."""

        qualified = self.ib.qualifyContracts(contract)
        if not qualified or qualified[0] is None:
            raise RuntimeError(f"Failed to qualify contract: {contract!r}")
        return qualified[0]

    def get_stock_contract(self, symbol: str, currency: str = CURRENCY, exchange: str = EXCHANGE) -> Contract:
        """Build and qualify a stock contract for the requested symbol."""

        return self.qualify(Stock(symbol, exchange, currency))


@dataclass
class DownloadContext:
    """Context bundle for historical monthly downloads."""

    broker: IBBroker
    duration_str: str


def build_download_context(cfg: SimConfig, logger: logging.Logger) -> DownloadContext:
    """Create a connected IBKR download context using project-standard host and client settings."""

    broker = IBBroker(HOST, PORT, CLIENT_ID)
    broker.connect()
    broker.ib.reqMarketDataType(3)
    logger.info("Connected to IBKR via ib_async at %s:%s with clientId=%s", HOST, PORT, CLIENT_ID)
    return DownloadContext(broker=broker, duration_str=_compute_duration_str(cfg))


def close_download_context(context: DownloadContext) -> None:
    """Disconnect the shared IBKR session used for downloads."""

    context.broker.disconnect()


def download_monthly_bars(
    cfg: SimConfig,
    context: DownloadContext,
    ticker: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Download monthly bars from IBKR with retries and normalize them into a cache-ready DataFrame."""

    ensure_ticker_logger(logger, ticker)
    contract = context.broker.get_stock_contract(ticker)
    last_error: Exception | None = None

    for attempt in range(1, cfg.ibkr_retry_attempts + 1):
        logger.info(
            "%s | IBKR download attempt %s/%s for %s monthly bars, duration=%s",
            ticker,
            attempt,
            cfg.ibkr_retry_attempts,
            ticker,
            context.duration_str,
        )
        try:
            bars = context.broker.ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr=context.duration_str,
                barSizeSetting="1 month",
                whatToShow="TRADES",
                useRTH=1,
                formatDate=1,
            )
            if not bars:
                raise RuntimeError(f"No monthly bars returned for {ticker}.")

            records: list[dict[str, Any]] = []
            for bar in bars:
                timestamp = pd.Timestamp(bar.date).to_period("M").to_timestamp(how="start")
                records.append(
                    {
                        "date": timestamp,
                        "open": float(bar.open),
                        "high": float(bar.high),
                        "low": float(bar.low),
                        "close": float(bar.close),
                        "volume": float(bar.volume),
                    }
                )

            frame = pd.DataFrame(records).drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
            frame["monthly_return"] = frame["close"].pct_change()
            logger.info("%s | IBKR download succeeded on attempt %s with %s monthly bars", ticker, attempt, len(frame))
            return frame
        except Exception as exc:
            last_error = exc
            logger.warning("%s | IBKR download failed on attempt %s: %s", ticker, attempt, exc)
            if attempt < cfg.ibkr_retry_attempts:
                time.sleep(cfg.ibkr_retry_delay_seconds)

    raise RuntimeError(f"IBKR monthly download failed for {ticker}") from last_error


def write_cache(frame: pd.DataFrame, ticker: str, cfg: SimConfig) -> Path:
    """Persist the monthly cache in the configured file format."""

    cache_path = cache_file_path(ticker, cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cfg.data_format.lower() == "csv":
        frame.to_csv(cache_path, index=False)
    else:
        frame.to_parquet(cache_path, index=False)
    return cache_path


def cache_file_path(ticker: str, cfg: SimConfig) -> Path:
    """Return the cache path for a ticker under the configured storage format."""

    extension = "csv" if cfg.data_format.lower() == "csv" else "parquet"
    return Path("cache") / f"{ticker}_monthly.{extension}"


def _compute_duration_str(cfg: SimConfig) -> str:
    resolved_periods = cfg.resolve_periods()
    earliest_start = min(pd.Period(start, freq="M") for start, _ in resolved_periods.values())
    today_period = pd.Period(date.today(), freq="M")
    month_span = max((today_period.year - earliest_start.year) * 12 + today_period.month - earliest_start.month + 1, 1)
    years = max(1, (month_span + 11) // 12)
    return f"{years} Y"
