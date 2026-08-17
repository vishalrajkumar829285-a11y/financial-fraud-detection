"""Model metrics and figures."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report, confusion_matrix

def evaluate_model(model, x_test, y_test) -> tuple[dict, np.ndarray, np.ndarray]:
    pred = model.predict(x_test)
    prob = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else pred
    metrics = {"accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
               "recall": recall_score(y_test, pred, zero_division=0), "f1": f1_score(y_test, pred, zero_division=0),
               "roc_auc": roc_auc_score(y_test, prob) if len(np.unique(y_test)) == 2 else float("nan"),
               "classification_report": classification_report(y_test, pred, zero_division=0), "confusion_matrix": confusion_matrix(y_test, pred).tolist()}
    return metrics, pred, prob

def comparison_frame(results: dict) -> pd.DataFrame:
    return pd.DataFrame(results).T.sort_values("f1", ascending=False)

def generate_shap_explanations(model, features, output_dir: str = "images") -> list[str]:
    """Save SHAP summary and single-transaction waterfall plots when SHAP is installed."""
    try:
        import shap
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    preprocessor = model.named_steps.get("preprocess") if hasattr(model, "named_steps") else None
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    transformed = preprocessor.transform(features) if preprocessor else features
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = preprocessor.get_feature_names_out() if preprocessor else list(features.columns)
    background = transformed[: min(100, len(transformed))]
    explainer = shap.Explainer(estimator, background, feature_names=names)
    values = explainer(transformed[: min(500, len(transformed))])
    shap.plots.beeswarm(values, show=False); plt.tight_layout(); summary = folder / "shap_summary.png"; plt.savefig(summary, dpi=150); plt.close()
    shap.plots.waterfall(values[0], show=False); plt.tight_layout(); waterfall = folder / "shap_waterfall.png"; plt.savefig(waterfall, dpi=150); plt.close()
    return [str(summary), str(waterfall)]
