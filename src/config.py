from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, MODEL_DIR, IMAGE_DIR = ROOT / "dataset", ROOT / "model", ROOT / "images"
REPORT_DIR, DASHBOARD_DIR = ROOT / "reports", ROOT / "dashboard"
RANDOM_STATE = 42
TARGET_CANDIDATES = ("is_fraud", "fraud", "class", "target", "label", "fraud_flag")
MODEL_PATH = MODEL_DIR / "fraud_model.pkl"
METADATA_PATH = MODEL_DIR / "metadata.json"
