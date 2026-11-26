"""Chronological demand model training and persistence."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from .data_preprocessing import feature_frame

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
CATEGORICAL = ["category", "cuisine", "center_type"]

def train_models(df: pd.DataFrame, progress=None):
    df = df.dropna(subset=["week", "num_orders"]).sort_values("week").copy()
    weeks = sorted(df.week.unique())
    if len(weeks) < 2: raise ValueError("At least two distinct weeks are required for a chronological train/test split.")
    test_count = max(1, int(np.ceil(len(weeks) * .2)))
    test_weeks = set(weeks[-test_count:])
    train_df, test_df = df[~df.week.isin(test_weeks)], df[df.week.isin(test_weeks)]
    if train_df.empty or test_df.empty: raise ValueError("Unable to create chronological split.")
    X_train, X_test = feature_frame(train_df), feature_frame(test_df)
    y_train = pd.to_numeric(train_df.num_orders)
    y_test = pd.to_numeric(test_df.num_orders)
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=14, min_samples_leaf=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=42),
    }
    numeric = [c for c in X_train.columns if c not in CATEGORICAL]
    results, predictions = {}, {}
    for i, (name, estimator) in enumerate(models.items(), 1):
        prep = ColumnTransformer([("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL), ("num", SimpleImputer(strategy="median"), numeric)])
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = np.maximum(0, pipe.predict(X_test))
        results[name] = {"MAE": float(mean_absolute_error(y_test, pred)), "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))), "R2": float(r2_score(y_test, pred))}
        predictions[name] = {"actual": y_test.to_numpy(), "predicted": pred, "weeks": test_df.week.to_numpy()}
        if progress: progress(i / len(models), f"Trained {name}")
        models[name] = pipe
    best = min(results, key=lambda n: results[n]["RMSE"])
    return {"models": models, "metrics": results, "predictions": predictions, "best_model": best, "train_max_week": float(train_df.week.max()), "test_min_week": float(test_df.week.min()), "train_rows": len(train_df), "test_rows": len(test_df)}

def save_bundle(bundle, directory=MODEL_DIR):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle["models"][bundle["best_model"]], directory / "best_model.joblib")
    metadata = {k: v for k, v in bundle.items() if k not in {"models", "predictions"}}
    (directory / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

def load_saved_model(directory=MODEL_DIR):
    directory = Path(directory)
    model_path, meta_path = directory / "best_model.joblib", directory / "metrics.json"
    if not model_path.exists() or not meta_path.exists(): return None
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))
