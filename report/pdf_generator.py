from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import SimConfig
from utils.logger import ensure_ticker_logger

PAGE_SIZE = landscape((11.69 * inch, 8.27 * inch))
PERIOD_COLORS = {
    "full_history": "#4E79A7",
    "modern_smh": "#59A14F",
    "recent_regime": "#F28E2B",
}


def generate_all_reports(
    cfg: SimConfig,
    monthly_data: dict[str, pd.DataFrame],
    stats: dict[str, dict[str, dict[str, Any]]],
    logger: logging.Logger,
) -> None:
    """Generate one PDF report per ticker using reportlab with an embedded matplotlib chart."""

    output_dir = Path("output")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    for ticker, frame in monthly_data.items():
        ensure_ticker_logger(logger, ticker)
        pdf_path = output_dir / f"{ticker}_MBB_VaR_Report_{report_timestamp}.pdf"
        try:
            _build_single_report(cfg, ticker, frame, stats[ticker], pdf_path, report_timestamp)
            logger.info("%s | PDF generated successfully at %s", ticker, pdf_path)
        except Exception as exc:
            logger.exception("%s | PDF generation failed: %s", ticker, exc)


def _build_single_report(
    cfg: SimConfig,
    ticker: str,
    frame: pd.DataFrame,
    ticker_stats: dict[str, dict[str, Any]],
    pdf_path: Path,
    report_timestamp: str,
) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=PAGE_SIZE, leftMargin=0.4 * inch, rightMargin=0.4 * inch, topMargin=0.35 * inch, bottomMargin=0.35 * inch)
    story: list[Any] = []

    story.extend(_build_specs_page(cfg, ticker, frame, ticker_stats, styles, report_timestamp))
    story.append(PageBreak())
    story.extend(_build_results_page(cfg, ticker_stats, styles))
    story.append(PageBreak())
    story.extend(_build_chart_page(cfg, ticker, frame, styles))

    doc.build(story)


def _build_specs_page(
    cfg: SimConfig,
    ticker: str,
    frame: pd.DataFrame,
    ticker_stats: dict[str, dict[str, Any]],
    styles: Any,
    report_timestamp: str,
) -> list[Any]:
    resolved_periods = cfg.resolve_periods()
    report_timestamp_display = pd.to_datetime(report_timestamp, format="%Y%m%d_%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
    actual_start = pd.Timestamp(frame["date"].min()).strftime("%Y-%m")
    actual_end = pd.Timestamp(frame["date"].max()).strftime("%Y-%m")
    content = [
        Paragraph(f"<b>{ticker} MBB VaR Report - Specs</b>", styles["Title"]),
        Spacer(1, 0.15 * inch),
        Paragraph(f"Ticker: {ticker}", styles["BodyText"]),
        Paragraph(f"Report generated: {report_timestamp_display}", styles["BodyText"]),
        Paragraph(f"n_simulations: {cfg.n_simulations:,}", styles["BodyText"]),
        Paragraph(f"random_seed: {cfg.random_seed}", styles["BodyText"]),
        Paragraph(f"horizon_months: {cfg.horizon_months}", styles["BodyText"]),
        Paragraph(f"acceptable_annual_loss: {cfg.acceptable_annual_loss:.2%}", styles["BodyText"]),
        Paragraph(f"confidence_levels: {', '.join(f'{alpha:.1%}' for alpha in cfg.confidence_levels)}", styles["BodyText"]),
        Paragraph(f"Actual cached date range: {actual_start} to {actual_end}", styles["BodyText"]),
        Spacer(1, 0.12 * inch),
        Paragraph("<b>mu_annual_override by period</b>", styles["Heading3"]),
    ]
    for period_name, payload in ticker_stats.items():
        label = period_name
        if payload["start_adjusted"]:
            label = f"{label} (start adjusted to {payload['start']})"
        content.append(Paragraph(f"{label}: {payload['mu_annual_override']}", styles["BodyText"]))

    content.append(Spacer(1, 0.12 * inch))
    content.append(Paragraph("<b>Configured period / block combinations</b>", styles["Heading3"]))
    for period_name, (start, end) in resolved_periods.items():
        blocks = ", ".join(str(item) for item in cfg.BLOCK_LENGTHS[period_name])
        period_start_display = ticker_stats[period_name]["start"]
        adjusted_suffix = f" (start adjusted to {period_start_display})" if ticker_stats[period_name]["start_adjusted"] else ""
        content.append(Paragraph(f"{period_name}: {period_start_display} to {end}{adjusted_suffix}; blocks = [{blocks}]", styles["BodyText"]))
    return content


def _build_results_page(cfg: SimConfig, ticker_stats: dict[str, dict[str, Any]], styles: Any) -> list[Any]:
    content: list[Any] = [Paragraph("<b>Results Tables</b>", styles["Title"]), Spacer(1, 0.12 * inch)]
    for period_name, payload in ticker_stats.items():
        adjusted_suffix = f" (start adjusted to {payload['start']})" if payload["start_adjusted"] else ""
        content.append(Paragraph(f"<b>{period_name}, {payload['start']} to {payload['end']}{adjusted_suffix}</b>", styles["Heading3"]))
        if payload["status"] != "ok":
            content.append(Paragraph(payload["message"], styles["BodyText"]))
            content.append(Spacer(1, 0.15 * inch))
            continue

        alpha_labels = [f"{alpha:.1%}" for alpha in cfg.confidence_levels]
        header = ["Block"] + [f"{label} VaR" for label in alpha_labels] + [f"{label} CVaR" for label in alpha_labels] + [f"Impl. w ({label})" for label in alpha_labels]
        rows = [header]
        for row in payload["block_rows"]:
            metrics = row["metrics"]
            data_cells = [f"Block = {row['block_length']} months"]
            data_cells.extend(_fmt_pct(metrics[alpha]["var"]) for alpha in cfg.confidence_levels)
            data_cells.extend(_fmt_pct(metrics[alpha]["cvar"]) for alpha in cfg.confidence_levels)
            data_cells.extend(_fmt_pct_or_na(metrics[alpha]["implied_weight"]) for alpha in cfg.confidence_levels)
            rows.append(data_cells)

        metric_columns = len(header) - 1
        table = Table(rows, colWidths=[1.4 * inch] + [0.92 * inch] * metric_columns, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2F3")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.lightgrey]),
                ]
            )
        )
        content.append(table)
        content.append(Spacer(1, 0.18 * inch))
    return content


def _build_chart_page(cfg: SimConfig, ticker: str, frame: pd.DataFrame, styles: Any) -> list[Any]:
    chart_buffer = _render_chart_buffer(cfg, ticker, frame)
    return [
        Paragraph(f"<b>{ticker} Monthly Price History with Sample Periods</b>", styles["Title"]),
        Spacer(1, 0.18 * inch),
        Image(chart_buffer, width=10.4 * inch, height=6.5 * inch),
    ]


def _render_chart_buffer(cfg: SimConfig, ticker: str, frame: pd.DataFrame) -> BytesIO:
    resolved_periods = cfg.resolve_periods()
    plot_frame = frame.copy()
    plot_frame["cum_index"] = 100.0 * (plot_frame["close"] / float(plot_frame["close"].iloc[0]))

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    ax.plot(plot_frame["date"], plot_frame["cum_index"], color="black", linewidth=1.5, label="Cumulative index (100 base)")

    for period_name, (start, end) in resolved_periods.items():
        color = PERIOD_COLORS.get(period_name, "#808080")
        start_ts = pd.Period(start, freq="M").to_timestamp(how="start")
        end_ts = pd.Period(end, freq="M").to_timestamp(how="end")
        ax.axvspan(start_ts, end_ts, color=color, alpha=0.16, label=f"{period_name}: {start} to {end}")

    ax.set_title(f"{ticker} Monthly Price History with Sample Periods")
    ax.set_xlabel("Time")
    ax.set_ylabel("Index Level")
    ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160)
    buffer.seek(0)
    plt.close(fig)
    return buffer


def _fmt_pct(value: float) -> str:
    return f"{value:.1%}"


def _fmt_pct_or_na(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1%}"
