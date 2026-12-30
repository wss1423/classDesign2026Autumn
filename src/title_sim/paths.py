from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_RESULTS = ROOT / "data" / "results"
CONFIG = ROOT / "config"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
