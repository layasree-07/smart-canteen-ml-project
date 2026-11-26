"""Demand inference helpers."""
import pandas as pd
from .data_preprocessing import feature_frame

def predict_orders(model, row: dict) -> float:
    prediction = float(model.predict(feature_frame(pd.DataFrame([row])))[0])
    return max(0.0, prediction)

def demand_category(prediction: float, reference_orders) -> str:
    values = pd.Series(reference_orders).dropna()
    if values.empty: return "Medium"
    low, high = values.quantile([.33, .67])
    return "Low" if prediction < low else "High" if prediction >= high else "Medium"
