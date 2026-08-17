"""Dataset inspection and leakage-safe preprocessing."""
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import TARGET_CANDIDATES

@dataclass
class DatasetProfile:
    rows: int; columns: int; target: str | None; duplicates: int
    missing: dict; numeric: list; categorical: list; datetime: list; imbalance: dict

def detect_target(df: pd.DataFrame) -> str | None:
    normalized = {str(c).lower().strip().replace(" ", "_"): c for c in df.columns}
    for name in TARGET_CANDIDATES:
        if name in normalized:
            return normalized[name]
    binary = [c for c in df if df[c].nunique(dropna=True) == 2]
    return binary[-1] if binary else None

def detect_datetime_columns(df: pd.DataFrame) -> list[str]:
    result = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) or any(x in col.lower() for x in ("date", "time", "timestamp")):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.6:
                result.append(col)
    return result

def profile_dataset(df: pd.DataFrame, target: str | None = None) -> DatasetProfile:
    target = target or detect_target(df)
    dates = detect_datetime_columns(df)
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in df.columns if c not in numeric and c not in dates]
    imbalance = df[target].value_counts(dropna=False).to_dict() if target else {}
    return DatasetProfile(len(df), len(df.columns), target, int(df.duplicated().sum()),
                          df.isna().sum().to_dict(), numeric, categorical, dates, imbalance)

def prepare_features(df: pd.DataFrame, target: str | None = None) -> tuple[pd.DataFrame, pd.Series | None, list[str]]:
    """Drop duplicates, derive date parts, cap extreme numeric values and separate target."""
    data = df.copy().drop_duplicates().replace([np.inf, -np.inf], np.nan)
    target = target or detect_target(data)
    y = data.pop(target) if target and target in data else None
    for col in detect_datetime_columns(data):
        dt = pd.to_datetime(data[col], errors="coerce")
        data[f"{col}_hour"] = dt.dt.hour
        data[f"{col}_day"] = dt.dt.day
        data[f"{col}_month"] = dt.dt.month
        data = data.drop(columns=col)
    for col in data.select_dtypes(include=np.number):
        lo, hi = data[col].quantile([0.01, 0.99])
        if pd.notna(lo) and pd.notna(hi) and lo < hi:
            data[col] = data[col].clip(lo, hi)
    return data, y, data.columns.tolist()

def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ], remainder="drop")
