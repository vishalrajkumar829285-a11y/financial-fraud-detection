"""EDA visualizations saved to images/ and reusable in dashboards."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from .config import IMAGE_DIR
from .preprocessing import detect_target, detect_datetime_columns

def save_eda_plots(df: pd.DataFrame, target: str | None = None, output_dir: Path = IMAGE_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True); target = target or detect_target(df); saved = []
    def finish(name):
        path = output_dir / name; plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(); saved.append(path)
    if target:
        sns.countplot(data=df, x=target); plt.title("Class Distribution"); finish("class_distribution.png")
        plt.figure(figsize=(6, 6)); df[target].value_counts().plot.pie(autopct="%1.1f%%"); plt.ylabel(""); plt.title("Fraud Share"); finish("fraud_pie_chart.png")
    plt.figure(figsize=(10, 6)); sns.heatmap(df.isna(), cbar=False); plt.title("Missing Value Heatmap"); finish("missing_values.png")
    numeric = df.select_dtypes("number")
    if not numeric.empty:
        plt.figure(figsize=(10, 7)); sns.heatmap(numeric.corr(), cmap="coolwarm", center=0); plt.title("Correlation Heatmap"); finish("correlation_heatmap.png")
        col = numeric.columns[0]; sns.histplot(df[col], kde=True); plt.title(f"Distribution: {col}"); finish("histogram.png")
        sns.boxplot(x=df[col]); plt.title(f"Outliers: {col}"); finish("boxplot.png")
        if target:
            plt.figure(figsize=(8, 5)); sns.violinplot(data=df, x=target, y=col); plt.title(f"{col} by Class"); finish("violin_plot.png")
            plt.figure(figsize=(8, 5)); sns.scatterplot(data=df, x=col, y=numeric.columns[min(1, len(numeric)-1)], hue=target); plt.title("Fraud Scatter Plot"); finish("scatter_plot.png")
        pair_numeric = [column for column in numeric.columns if column != target]
        if len(pair_numeric) >= 2:
            cols = pair_numeric[: min(4, len(pair_numeric))]
            pair = sns.pairplot(df[cols + ([target] if target else [])].dropna(), hue=target if target else None, corner=True)
            pair.figure.savefig(output_dir / "pair_plot.png", dpi=150); plt.close("all"); saved.append(output_dir / "pair_plot.png")
    categories = [c for c in df.columns if c not in numeric.columns and c not in detect_datetime_columns(df)]
    if target and categories:
        category = categories[0]
        plt.figure(figsize=(10, 5)); order = df.groupby(category)[target].mean().sort_values(ascending=False).head(10).index
        sns.barplot(data=df, x=category, y=target, order=order, estimator="mean"); plt.xticks(rotation=35, ha="right"); plt.title("Top Fraud Categories"); finish("top_fraud_categories.png")
    for date_col in detect_datetime_columns(df):
        if target:
            dates = pd.to_datetime(df[date_col], errors="coerce")
            daily = df.assign(_date=dates.dt.date).groupby("_date")[target].mean().reset_index()
            plt.figure(figsize=(10, 5)); sns.lineplot(data=daily, x="_date", y=target); plt.xticks(rotation=35, ha="right"); plt.title("Daily Fraud Rate"); finish("daily_fraud.png")
            hourly = df.assign(_hour=dates.dt.hour).groupby("_hour")[target].mean().reset_index()
            plt.figure(figsize=(8, 5)); sns.barplot(data=hourly, x="_hour", y=target); plt.title("Hourly Fraud Rate"); finish("hourly_fraud.png")
        break
    return saved
