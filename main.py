from config import SimConfig
from data.loader import load_or_download_all
from bootstrap.mbb import run_all_simulations
from bootstrap.stats import compute_all_stats
from report.pdf_generator import generate_all_reports
from utils.logger import setup_logger

if __name__ == "__main__":
    cfg = SimConfig()
    logger = setup_logger()
    monthly_data = load_or_download_all(cfg, logger)
    simulation_results = run_all_simulations(cfg, monthly_data, logger)
    stats = compute_all_stats(cfg, simulation_results)
    generate_all_reports(cfg, monthly_data, stats, logger)

