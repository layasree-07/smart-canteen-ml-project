from src.data_preprocessing import validate_frame, feature_frame
from src.model_training import train_models
from src.prediction import demand_category, predict_orders
from src.waste_analytics import validate_waste, summarize_waste
import pandas as pd

def sample_orders():
    rows=[]
    for week in range(1,11):
        for meal in (1,2):
            rows.append({"week":week,"center_id":11,"meal_id":meal,"checkout_price":9+meal,"base_price":10+meal,"emailer_for_promotion":week%2,"homepage_featured":0,"num_orders":20+week*meal,"category":"A" if meal==1 else "B","cuisine":"Thai","city_code":1,"region_code":2,"center_type":"A","op_area":3.0})
    return pd.DataFrame(rows)

def test_required_columns_and_feature_creation():
    x=feature_frame(sample_orders().iloc[[0]])
    assert x.loc[0,"year"] == 0 and x.loc[0,"week_of_year"] == 1
    assert "price_ratio" in x

def test_category_uses_data_quantiles():
    assert demand_category(1,[1,2,3,4,5]) == "Low"
    assert demand_category(5,[1,2,3,4,5]) == "High"

def test_waste_validation_and_summary():
    df=pd.DataFrame({"prepared_quantity":[10],"sold_quantity":[7],"wasted_quantity":[2]})
    assert not validate_waste(df)
    assert summarize_waste(df)["waste_rate"] == .2
    assert validate_waste(pd.DataFrame({"prepared_quantity":[2],"sold_quantity":[2],"wasted_quantity":[1]}))

def test_train_schema_validation():
    required=["id","week","center_id","meal_id","checkout_price","base_price","emailer_for_promotion","homepage_featured","num_orders"]
    assert validate_frame(pd.DataFrame(columns=required),"train") == []

def test_training_and_prediction():
    bundle=train_models(sample_orders())
    assert set(bundle["metrics"]) == {"Linear Regression","Decision Tree","Random Forest"}
    estimate=predict_orders(bundle["models"][bundle["best_model"]],sample_orders().iloc[-1].to_dict())
    assert estimate >= 0
