"""Validation and summaries for independent waste records."""
import pandas as pd
REQUIRED = {"prepared_quantity", "sold_quantity", "wasted_quantity"}

def validate_waste(df):
    errors = []
    missing = REQUIRED - set(df.columns)
    if missing: return [f"Missing columns: {', '.join(sorted(missing))}"]
    numeric = df[list(REQUIRED)].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any(): errors.append("Quantity columns must contain numeric values with no missing entries.")
    elif (numeric < 0).any().any(): errors.append("Quantities cannot be negative.")
    elif (numeric.wasted_quantity > numeric.prepared_quantity).any(): errors.append("wasted_quantity cannot exceed prepared_quantity.")
    elif (numeric.sold_quantity + numeric.wasted_quantity > numeric.prepared_quantity).any(): errors.append("sold_quantity plus wasted_quantity cannot exceed prepared_quantity.")
    return errors

def summarize_waste(df):
    errors = validate_waste(df)
    if errors: raise ValueError(" ".join(errors))
    totals = df[list(REQUIRED)].apply(pd.to_numeric).sum()
    prepared, sold, wasted = totals.prepared_quantity, totals.sold_quantity, totals.wasted_quantity
    return {"prepared": prepared, "sold": sold, "wasted": wasted, "waste_rate": wasted / prepared if prepared else 0.0}
