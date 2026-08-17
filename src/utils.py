"""Shared I/O and safe utility helpers."""
import json
from pathlib import Path
import pandas as pd
from .logger import get_logger

logger = get_logger(__name__)

def read_csv_safely(path_or_buffer) -> pd.DataFrame:
    """Read CSV using common encodings with useful failure context."""
    errors = []
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            if hasattr(path_or_buffer, "seek"):
                path_or_buffer.seek(0)
            return pd.read_csv(path_or_buffer, encoding=encoding)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
    raise ValueError(f"Could not read CSV. Details: {errors[-1]}")

def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
