# Financial Fraud Detection using Machine Learning

An end-to-end, dataset-agnostic fraud detection project with automated profiling, cleaning, EDA, model comparison, tuning, explainability-ready architecture, Streamlit dashboard and Power BI guide.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.generate_documents
python -m src.model_training dataset/transactions.csv --target is_fraud
streamlit run app.py
```

Place a labelled CSV in `dataset/`. The system detects standard target names such as `is_fraud`, `fraud`, `class`, `target` and `label`; otherwise pass `--target`. The app has a small demo dataset so its interface can be explored before data is uploaded.

## Workflow

1. Profile rows, types, missing values, duplicates, categories and class imbalance.
2. Remove duplicates, extract date features, cap extremes, impute, encode and scale in a leakage-safe pipeline.
3. Compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, Extra Trees, KNN, SVM and optional XGBoost, LightGBM and CatBoost.
4. Select by F1, tune eligible best models, save artifacts and serve predictions.

## Project outputs

- `model/fraud_model.pkl` and `model/metadata.json` after training
- `images/` EDA charts after running `save_eda_plots`
- `reports/Project_Report.pdf` and `reports/Presentation_Content.docx` after document generation
- `powerbi/Dashboard_Guide.md` with visuals and DAX

## Technologies

Python 3.11+, pandas, scikit-learn, Streamlit, Plotly, SHAP, XGBoost, LightGBM, CatBoost and Power BI.

## Future scope

Streaming ingestion, drift detection, human feedback loops, role-based access, and API deployment.
