from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

SOURCE_DATA_DIR = BASE_DIR / "src_data"
OUTPUT_DIR = BASE_DIR / "outputs"


MARKET_FILES = {
    "ENNAKL": "Ennakl.csv",
    "COLORADO": "Colorado.csv",
    "ADI": "ADI.csv",
    "CMGP": "CMGP.csv",
    "TGCC": "TGCC.csv",
    "HPS": "HPs.csv",
    "Disway": "Disway.csv",
    "MASI": "MASI.csv",
}


BENCHMARK_NAME = "MASI"


INITIAL_CAPITAL = 35_000

TRADING_DAYS = 250

RISK_FREE_RATE = 0.025

CONFIDENCE_LEVEL = 0.95

MONTE_CARLO_SIMULATIONS = 10_000

MONTE_CARLO_HORIZON_DAYS = 250


INITIAL_WEIGHTS = {
    "ENNAKL": 0.1628,
    "COLORADO": 0.1628,
    "ADI": 0, # annulle du portfeuil suite au mauvais quant variables . 
    "CMGP": 0.1628,
    "TGCC": 0.1488,
    "HPS": 0.2,
    "Disway": 0.1628,
}