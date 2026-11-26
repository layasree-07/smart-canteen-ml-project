# Smart Canteen — Food Demand Forecasting and Waste Management

A Streamlit application that uses the Genpact food demand dataset to compare regression models and forecast future meal orders. Waste reporting is separate and requires user supplied prepared, sold and wasted quantities.

## Problem statement

Canteens need a practical estimate of meal demand to inform preparation decisions. Historical order counts, price, promotion, meal and center descriptors are used to build that estimate. Order counts are not prepared quantities and cannot be used to infer food waste.

## Features

- Dataset validation, previews, schema summaries and key-based joins.
- Weekly, meal, center, price and promotion exploratory charts based on loaded CSV values.
- Chronological model comparison for Linear Regression, Decision Tree and Random Forest using MAE, RMSE and R².
- Saved best model and interactive forecasts for a selected center, meal, week, price and promotions.
- Independent waste CSV validation and analytics.

## Technology stack

Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, Joblib and Pytest.

## Dataset source

Genpact Food Demand Forecasting: https://www.kaggle.com/competitions/food-demand-forecasting. Place `train.csv`, `meal_info.csv` and `fulfilment_center_info.csv` in `data/`.

## Installation and run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Use **Model Training** to train and save the estimator. Use **Waste Analytics** only with a separate CSV containing numeric `prepared_quantity`, `sold_quantity` and `wasted_quantity` columns.

Run tests with `pytest`.

## Project structure

```text
app.py                 Streamlit dashboard and navigation
src/                   Validation, features, model training, prediction, waste logic
pages/                 Reserved for Streamlit page modules
data/                  Source CSV files (kept unchanged)
models/                Saved model and evaluation metadata (generated)
tests/                 Automated checks
```
