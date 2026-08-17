"""Reusable domain-oriented financial features."""
import pandas as pd
import numpy as np

def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    amount_cols = [c for c in data.columns if "amount" in c.lower() and pd.api.types.is_numeric_dtype(data[c])]
    for col in amount_cols:
        data[f"{col}_log"] = np.log1p(data[col].clip(lower=0))
        data[f"{col}_is_large"] = (data[col] > data[col].quantile(0.95)).astype(int)
    return data
