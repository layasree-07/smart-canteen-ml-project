"""Load and validate the Genpact food demand forecasting data."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILES = {
    "train": ROOT / "data" / "train.csv",
    "meal": ROOT / "data" / "meal_info.csv",
    "center": ROOT / "data" / "fulfilment_center_info.csv",
}
REQUIRED = {
    "train": {"id", "week", "center_id", "meal_id", "checkout_price", "base_price", "emailer_for_promotion", "homepage_featured", "num_orders"},
    "meal": {"meal_id", "category", "cuisine"},
    "center": {"center_id", "city_code", "region_code", "center_type", "op_area"},
}

def validate_frame(df: pd.DataFrame, kind: str) -> list[str]:
    missing = sorted(REQUIRED[kind] - set(df.columns))
    errors = [f"Missing required columns: {', '.join(missing)}"] if missing else []
    if kind in ("meal", "center"):
        key = "meal_id" if kind == "meal" else "center_id"
        if key in df and df[key].duplicated().any(): errors.append(f"{key} must be unique in {kind} data")
    if kind == "train" and not df.empty:
        if (pd.to_numeric(df["week"], errors="coerce").isna()).any(): errors.append("week must be numeric")
        if (pd.to_numeric(df["num_orders"], errors="coerce").dropna() < 0).any(): errors.append("num_orders cannot be negative")
    return errors

def load_data(files=None):
    paths = files or DEFAULT_FILES
    frames = {k: pd.read_csv(v) for k, v in paths.items()}
    for kind, frame in frames.items():
        errors = validate_frame(frame, kind)
        if errors: raise ValueError(f"Invalid {kind} file: {'; '.join(errors)}")
    train = frames["train"].drop_duplicates().copy()
    meals = frames["meal"].drop_duplicates(subset="meal_id").copy()
    centers = frames["center"].drop_duplicates(subset="center_id").copy()
    merged = train.merge(meals, on="meal_id", how="left", validate="many_to_one").merge(centers, on="center_id", how="left", validate="many_to_one")
    return train, meals, centers, merged

def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["week"] = pd.to_numeric(x["week"], errors="coerce")
    x["year"] = (x["week"].fillna(1).astype(int) - 1) // 52
    x["week_of_year"] = (x["week"].fillna(1).astype(int) - 1) % 52 + 1
    x["price_ratio"] = pd.to_numeric(x["checkout_price"], errors="coerce") / pd.to_numeric(x["base_price"], errors="coerce").replace(0, float("nan"))
    cols = ["week", "year", "week_of_year", "center_id", "meal_id", "checkout_price", "base_price", "emailer_for_promotion", "homepage_featured", "price_ratio", "category", "cuisine", "city_code", "region_code", "center_type", "op_area"]
    for col in cols:
        if col not in x: x[col] = "Unknown" if col in {"category", "cuisine", "center_type"} else 0
    return x[cols]
