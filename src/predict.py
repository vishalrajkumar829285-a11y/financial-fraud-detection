"""Prediction service used by CLI and Streamlit."""
import joblib
import pandas as pd
from .config import MODEL_PATH, METADATA_PATH
from .utils import load_json
from .feature_engineering import add_financial_features

class FraudPredictor:
    def __init__(self, model_path=MODEL_PATH):
        self.model = joblib.load(model_path)
        self.metadata = load_json(METADATA_PATH)
    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        output = frame.copy()
        features = add_financial_features(frame)
        for column in self.metadata.get("features", []):
            if column not in features:
                features[column] = pd.NA
        probability = self.model.predict_proba(features)[..., 1]
        output["fraud_probability"] = probability
        output["fraud_prediction"] = (probability >= 0.5).astype(int)
        output["risk_level"] = pd.cut(probability, [-.01, .25, .5, .75, 1], labels=["Low", "Medium", "High", "Critical"])
        return output
