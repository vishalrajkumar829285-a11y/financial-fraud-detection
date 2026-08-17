import pandas as pd
from src.preprocessing import detect_target, prepare_features, profile_dataset

def test_profile_and_prepare_features():
    frame = pd.DataFrame({"amount": [1, 2, 2], "timestamp": ["2026-01-01", "2026-01-02", "2026-01-02"], "is_fraud": [0, 1, 1]})
    assert detect_target(frame) == "is_fraud"
    profile = profile_dataset(frame)
    assert profile.rows == 3 and profile.target == "is_fraud"
    features, target, _ = prepare_features(frame)
    assert "timestamp_hour" in features.columns and target.tolist() == [0, 1]
