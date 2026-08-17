"""Plotly figures used by Streamlit."""
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def class_distribution(df: pd.DataFrame, target: str): return px.pie(df, names=target, title="Fraud vs. Non-Fraud")
def amount_distribution(df: pd.DataFrame, column: str): return px.histogram(df, x=column, nbins=50, title="Transaction Amount Distribution")
def risk_gauge(probability: float):
    return go.Figure(go.Indicator(mode="gauge+number", value=probability * 100, number={"suffix":"%"}, title={"text":"Fraud Risk"}, gauge={"axis":{"range":[0,100]},"bar":{"color":"#ef4444"},"steps":[{"range":[0,25],"color":"#22c55e"},{"range":[25,50],"color":"#facc15"},{"range":[50,75],"color":"#f97316"},{"range":[75,100],"color":"#dc2626"}]}))
