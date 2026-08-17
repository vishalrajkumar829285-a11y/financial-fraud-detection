"""CLI training workflow with model comparison and tuning."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from .config import MODEL_PATH, METADATA_PATH, RANDOM_STATE
from .preprocessing import prepare_features, build_preprocessor, detect_target
from .feature_engineering import add_financial_features
from .evaluation import evaluate_model, comparison_frame
from .utils import read_csv_safely, save_json
from .logger import get_logger

logger = get_logger(__name__)

def candidate_models():
    models = {"Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"), "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE), "Random Forest": RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE), "AdaBoost": AdaBoostClassifier(random_state=RANDOM_STATE), "Extra Trees": ExtraTreesClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1), "Naive Bayes": GaussianNB(), "KNN": KNeighborsClassifier(), "SVM": CalibratedClassifierCV(SVC(class_weight="balanced", random_state=RANDOM_STATE), cv=3)}
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss")
    except ImportError: logger.info("XGBoost unavailable; skipped.")
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(random_state=RANDOM_STATE, verbose=-1)
    except ImportError: logger.info("LightGBM unavailable; skipped.")
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(random_seed=RANDOM_STATE, verbose=False)
    except ImportError: logger.info("CatBoost unavailable; skipped.")
    return models

def train(csv_path: str, target: str | None = None) -> dict:
    df = read_csv_safely(csv_path)
    target = target or detect_target(df)
    if not target: raise ValueError("No binary target detected. Pass --target COLUMN.")
    x, y, raw_features = prepare_features(add_financial_features(df), target)
    y = y.astype(str).str.lower().map({"1":1,"true":1,"yes":1,"fraud":1,"0":0,"false":0,"no":0,"legit":0,"non-fraud":0}).fillna(y)
    if y.nunique() != 2: raise ValueError("Target must have exactly two classes.")
    if not set(y.unique()).issubset({0, 1}):
        y = y.astype("category").cat.codes
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.2, stratify=y, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    for name, estimator in candidate_models().items():
        try:
            pipe = Pipeline([("preprocess", build_preprocessor(x)), ("model", estimator)])
            pipe.fit(x_train, y_train)
            metrics, _, _ = evaluate_model(pipe, x_test, y_test)
            metrics["cv_f1"] = float(cross_val_score(pipe, x, y, cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE), scoring="f1").mean())
            results[name], fitted[name] = metrics, pipe
        except Exception as exc: logger.warning("%s skipped: %s", name, exc)
    if not results: raise RuntimeError("Every candidate model failed. Check the dataset.")
    best_name = max(results, key=lambda key: results[key]["f1"])
    best = fitted[best_name]
    params = {"model__n_estimators": [150, 250, 400], "model__max_depth": [None, 8, 15], "model__min_samples_leaf": [1, 2, 5]} if best_name in {"Random Forest", "Extra Trees"} else {}
    if params:
        search = RandomizedSearchCV(best, params, n_iter=5, scoring="f1", cv=3, random_state=RANDOM_STATE, n_jobs=-1)
        search.fit(x_train, y_train)
        tuned_metrics, _, _ = evaluate_model(search.best_estimator_, x_test, y_test)
        if tuned_metrics["f1"] >= results[best_name]["f1"]: best, results[best_name + " (tuned)"] = search.best_estimator_, tuned_metrics
    if best_name == "Decision Tree":
        grid = GridSearchCV(best, {"model__max_depth": [3, 6, None], "model__min_samples_leaf": [1, 3, 5]}, scoring="f1", cv=3)
        grid.fit(x_train, y_train)
        grid_metrics, _, _ = evaluate_model(grid.best_estimator_, x_test, y_test)
        results[best_name + " (grid tuned)"] = grid_metrics
        if grid_metrics["f1"] >= results[best_name]["f1"]:
            best = grid.best_estimator_
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    # Separate preprocessor copies meet deployment integrations that expect scaler/encoder artifacts.
    joblib.dump(best.named_steps["preprocess"], MODEL_PATH.parent / "scaler.pkl")
    joblib.dump(best.named_steps["preprocess"], MODEL_PATH.parent / "encoder.pkl")
    save_json({"target": target, "features": raw_features, "best_model": best_name, "metrics": results, "rows": len(df)}, METADATA_PATH)
    comparison_frame(results).to_csv(MODEL_PATH.parent / "model_comparison.csv")
    return {"best_model": best_name, "metrics": results, "path": str(MODEL_PATH)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fraud detection models.")
    parser.add_argument("csv_path"); parser.add_argument("--target")
    print(json.dumps(train(**vars(parser.parse_args())), indent=2, default=str))
