from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class SimConfig:
    """User-configurable parameters for the moving block bootstrap VaR workflow."""

    tickers: list[str] = field(default_factory=lambda: ["SMH", "SOXX", "QQQ", "SPY"])
    acceptable_annual_loss: float = 0.20
    n_simulations: int = 10_000
    random_seed: int = 42
    horizon_months: int = 12
    confidence_levels: list[float] = field(default_factory=lambda: [0.025, 0.05, 0.10])
    RE_DOWNLOAD_BARS: bool = False
    PERIODS: dict[str, tuple[str, str]] = field(
        default_factory=lambda: {
            "full_history": ("2001-01", "latest"),
            "modern_smh": ("2012-01", "latest"),
            "recent_regime": ("2019-01", "latest"),
        }
    )
    BLOCK_LENGTHS: dict[str, list[int]] = field(
        default_factory=lambda: {
            "full_history": [3, 6, 12],
            "modern_smh": [3, 6],
            "recent_regime": [2, 3],
        }
    )
    mu_annual_override: dict[str, str | float] = field(
        default_factory=lambda: {
            "full_history": "historical",
            "modern_smh": "historical",
            "recent_regime": "historical",
        }
    )
    data_format: str = "parquet"
    ibkr_retry_attempts: int = 5
    ibkr_retry_delay_seconds: int = 10

    def resolve_periods(self) -> dict[str, tuple[str, str]]:
        """
        Replace all PERIODS entries ending in 'latest' with the current month in YYYY-MM format.

        Returns:
            dict[str, tuple[str, str]]: Resolved period mapping for runtime use.
        """

        current_month = datetime.now().strftime("%Y-%m")
        return {
            name: (start, current_month if end == "latest" else end)
            for name, (start, end) in self.PERIODS.items()
        }
