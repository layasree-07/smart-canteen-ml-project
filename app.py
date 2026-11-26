"""Smart Canteen demand forecasting dashboard."""
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from src.data_preprocessing import DEFAULT_FILES, load_data, feature_frame
from src.model_training import train_models, save_bundle, load_saved_model
from src.prediction import predict_orders, demand_category
from src.waste_analytics import validate_waste, summarize_waste

st.set_page_config(page_title="Smart Canteen – Food Demand & Waste Prediction", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.5rem;max-width:1500px} [data-testid="stSidebar"]{background:#f4f7f5 !important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] small{color:#1f2933 !important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{color:#1f2933 !important}
[data-testid="stSidebar"] hr{border-color:#cbd5d1 !important}
.metric-card{background:#f1f7f3;border-radius:12px;padding:18px}
</style>""", unsafe_allow_html=True)
st.title("Smart Canteen – Food Demand & Waste Prediction")
st.caption("Food demand forecasting and waste management")
@st.cache_data(show_spinner="Loading and validating dataset…")
def cached_load(): return load_data()
try:
    train, meals, centers, data = cached_load()
except Exception as exc:
    st.error(f"Dataset could not be loaded: {exc}")
    st.info("Place train.csv, meal_info.csv and fulfilment_center_info.csv in the project's data/ folder, or upload them in Dataset Management.")
    train = meals = centers = data = None
pages = ["Home Dashboard", "Dataset Management", "Exploratory Data Analysis", "Model Training", "Demand Prediction", "Waste Analytics", "Model Performance", "About Project"]
page = st.sidebar.radio("Navigate", pages)
st.sidebar.divider()
st.sidebar.caption("Forecasts are estimates from historical orders. Demand records do not contain prepared or wasted quantities.")

if page == "Home Dashboard":
    st.header("Home Dashboard")
    if data is None: st.stop()
    saved = load_saved_model()
    a,b,c,d = st.columns(4)
    a.metric("Historical order records", f"{len(train):,}")
    b.metric("Meals", f"{data.meal_id.nunique():,}")
    c.metric("Fulfilment centers", f"{data.center_id.nunique():,}")
    d.metric("Weeks covered", f"{data.week.nunique():,}")
    weekly = data.groupby("week", as_index=False).num_orders.sum()
    st.plotly_chart(px.line(weekly, x="week", y="num_orders", title="Weekly total demand", labels={"num_orders":"Orders","week":"Week"}), use_container_width=True)
    if saved:
        model, meta = saved
        st.subheader("Saved model")
        st.write(f"Best model: **{meta['best_model']}**")
        st.json(meta["metrics"][meta["best_model"]])
    else: st.info("No trained model saved yet. Open Model Training to train and save one.")
elif page == "Dataset Management":
    st.header("Dataset Management")
    if data is not None:
        tabs = st.tabs(["Orders", "Meals", "Centers"])
        for tab, frame in zip(tabs, [train, meals, centers]):
            with tab:
                st.write(f"{len(frame):,} rows × {len(frame.columns)} columns")
                st.dataframe(frame.head(100), use_container_width=True)
                report = pd.DataFrame({"dtype":frame.dtypes.astype(str),"missing":frame.isna().sum(),"distinct":frame.nunique()})
                st.dataframe(report, use_container_width=True)
    st.subheader("Upload replacement CSV files")
    st.caption("Uploads are validated in memory for this session. Required columns must match the source dataset.")
    uploads = {"train":st.file_uploader("train.csv",type="csv",key="ut"),"meal":st.file_uploader("meal_info.csv",type="csv",key="um"),"center":st.file_uploader("fulfilment_center_info.csv",type="csv",key="uc")}
    if all(uploads.values()):
        from src.data_preprocessing import validate_frame
        kinds={k:pd.read_csv(v) for k,v in uploads.items()}
        issues=[f"{k}: {e}" for k,df in kinds.items() for e in validate_frame(df,k)]
        if issues: st.error("\n".join(issues))
        else: st.success("All uploaded files pass required-column and key checks.")
elif page == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")
    if data is None: st.stop()
    col1,col2=st.columns(2)
    with col1:
        wk=data.groupby("week",as_index=False).num_orders.sum()
        st.plotly_chart(px.line(wk,x="week",y="num_orders",title="Weekly demand"),use_container_width=True)
        meal=data.groupby(["meal_id","category"],as_index=False).num_orders.mean().sort_values("num_orders",ascending=False)
        st.plotly_chart(px.bar(meal.head(15),x="meal_id",y="num_orders",color="category",title="Top meals by average weekly orders"),use_container_width=True)
        st.dataframe(meal.tail(10).sort_values("num_orders"),use_container_width=True)
    with col2:
        center=data.groupby("center_id",as_index=False).num_orders.mean().sort_values("num_orders",ascending=False)
        st.plotly_chart(px.bar(center,x="center_id",y="num_orders",title="Average weekly demand by center"),use_container_width=True)
        st.plotly_chart(px.scatter(data.sample(min(len(data),8000),random_state=42),x="checkout_price",y="num_orders",color="emailer_for_promotion",opacity=.35,title="Checkout price, promotion and orders"),use_container_width=True)
        promos=data.groupby(["emailer_for_promotion","homepage_featured"],as_index=False).num_orders.mean()
        st.plotly_chart(px.bar(promos,x="emailer_for_promotion",y="num_orders",color="homepage_featured",barmode="group",title="Average orders by promotion flags"),use_container_width=True)
    st.subheader("Observed patterns")
    st.write(f"The highest average-demand meal is meal {int(meal.iloc[0].meal_id)} ({meal.iloc[0]['category']}); the lowest is meal {int(meal.iloc[-1].meal_id)} ({meal.iloc[-1]['category']}).")
    st.write(f"Average orders with email promotion: {data.loc[data.emailer_for_promotion==1,'num_orders'].mean():.1f}; without: {data.loc[data.emailer_for_promotion==0,'num_orders'].mean():.1f}. These are descriptive associations, not causal effects.")
elif page == "Model Training":
    st.header("Model Training")
    if data is None: st.stop()
    st.write("Models are evaluated on the latest 20% of distinct weeks, held out chronologically. Category encoding and numeric imputation are fitted on training rows only.")
    if st.button("Train and compare all models",type="primary"):
        bar=st.progress(0.0); status=st.empty()
        try:
            bundle=train_models(data,lambda p,msg:(bar.progress(p),status.write(msg)))
            save_bundle(bundle)
            st.session_state["bundle"]=bundle
            st.success(f"Saved {bundle['best_model']} as the best model by lowest holdout RMSE.")
        except Exception as exc: st.error(f"Training failed: {exc}")
    bundle=st.session_state.get("bundle")
    if bundle:
        st.dataframe(pd.DataFrame(bundle["metrics"]).T.sort_values("RMSE"),use_container_width=True)
        st.plotly_chart(px.bar(pd.DataFrame(bundle["metrics"]).T.reset_index(names="model"),x="model",y="RMSE",title="Holdout RMSE comparison"),use_container_width=True)
elif page == "Demand Prediction":
    st.header("Demand Prediction")
    if data is None: st.stop()
    saved=load_saved_model()
    if not saved: st.warning("Train and save a model first."); st.stop()
    model,meta=saved
    with st.form("predict"):
        x1,x2,x3=st.columns(3)
        center_id=x1.selectbox("Fulfilment center",sorted(data.center_id.unique()))
        meal_id=x2.selectbox("Meal",sorted(data.meal_id.unique()))
        week=x3.number_input("Future week",min_value=int(data.week.max())+1,value=int(data.week.max())+1)
        x4,x5,x6,x7=st.columns(4)
        checkout=x4.number_input("Checkout price",min_value=0.0,value=float(data.checkout_price.median()))
        base=x5.number_input("Base price",min_value=0.01,value=float(data.base_price.median()))
        email=x6.selectbox("Emailer promotion",[0,1])
        home=x7.selectbox("Homepage promotion",[0,1])
        submitted=st.form_submit_button("Predict orders",type="primary")
    if submitted:
        meal_row=data.loc[data.meal_id==meal_id].iloc[0]; center_row=data.loc[data.center_id==center_id].iloc[0]
        row={"week":week,"center_id":center_id,"meal_id":meal_id,"checkout_price":checkout,"base_price":base,"emailer_for_promotion":email,"homepage_featured":home,"category":meal_row.category,"cuisine":meal_row.cuisine,"city_code":center_row.city_code,"region_code":center_row.region_code,"center_type":center_row.center_type,"op_area":center_row.op_area}
        pred=predict_orders(model,row)
        cat=demand_category(pred,data.num_orders)
        st.metric("Predicted orders",f"{pred:,.0f}")
        st.info(f"Demand category: **{cat}**. Category cutoffs use the 33rd and 67th percentiles of historical order counts. Use the estimate as a planning input; actual demand can vary.")
elif page == "Waste Analytics":
    st.header("Waste Analytics")
    st.subheader("Illustrative example ? DEMO DATA")
    st.warning("This example uses real order counts from train.csv but assumed quantities: prepared = 110% of orders, sold = orders, and the remainder = waste. These are demonstration assumptions, not measured canteen waste. The demo is kept separate from uploaded records.")
    if data is not None:
        demo=data.sort_values(["week","center_id","meal_id"]).tail(100).copy()
        demo["prepared_quantity"]=(demo["num_orders"]*1.10).round().astype(int)
        demo["sold_quantity"]=demo["num_orders"].astype(int)
        demo["wasted_quantity"]=(demo["prepared_quantity"]-demo["sold_quantity"]).clip(lower=0)
        demo_show=demo[["week","center_id","meal_id","num_orders","prepared_quantity","sold_quantity","wasted_quantity"]].rename(columns={"num_orders":"historical_orders"})
        demo_stats=summarize_waste(demo_show.rename(columns={"historical_orders":"num_orders"}))
        a,b,c,d=st.columns(4); a.metric("Demo prepared",f"{demo_stats['prepared']:,.0f}"); b.metric("Demo sold (assumed)",f"{demo_stats['sold']:,.0f}"); c.metric("Demo waste (assumed)",f"{demo_stats['wasted']:,.0f}"); d.metric("Demo waste rate",f"{demo_stats['waste_rate']:.1%}")
        st.dataframe(demo_show,use_container_width=True)
    st.divider()
    st.subheader("Calculate actual waste from your records")
    st.caption("Upload a CSV with prepared_quantity, sold_quantity and wasted_quantity. These uploaded values are validated and analyzed separately from the DEMO DATA above.")
    upload=st.file_uploader("Upload actual waste records CSV",type="csv")
    if upload:
        try:
            waste=pd.read_csv(upload); errors=validate_waste(waste)
            if errors: st.error(" ".join(errors))
            else:
                st.success("Waste records validated. These figures come only from the uploaded file.")
                stats=summarize_waste(waste)
                a,b,c,d=st.columns(4); a.metric("Uploaded prepared",f"{stats['prepared']:,.0f}"); b.metric("Uploaded sold",f"{stats['sold']:,.0f}"); c.metric("Uploaded wasted",f"{stats['wasted']:,.0f}"); d.metric("Uploaded waste rate",f"{stats['waste_rate']:.1%}")
                st.plotly_chart(px.pie(names=["Sold","Wasted","Other prepared"],values=[stats['sold'],stats['wasted'],max(0,stats['prepared']-stats['sold']-stats['wasted'])],title="Actual uploaded waste record totals"),use_container_width=True)
        except Exception as exc: st.error(f"Could not read waste CSV: {exc}")
elif page == "Model Performance":
    st.header("Model Performance")
    bundle=st.session_state.get("bundle")
    if bundle:
        metrics=pd.DataFrame(bundle["metrics"]).T
        st.dataframe(metrics,use_container_width=True)
        chosen=st.selectbox("Model",list(bundle["predictions"]))
        p=bundle["predictions"][chosen]
        compare=pd.DataFrame({"Actual":p["actual"],"Predicted":p["predicted"],"Week":p["weeks"]})
        st.plotly_chart(px.scatter(compare,x="Actual",y="Predicted",color="Week",title="Actual vs predicted orders"),use_container_width=True)
        compare["Residual"]=compare.Actual-compare.Predicted
        st.plotly_chart(px.histogram(compare,x="Residual",title="Holdout residual distribution"),use_container_width=True)
        st.caption("MAE is average absolute error in orders; RMSE penalizes larger errors more; R² describes variance explained and can be negative on a holdout set.")
    else:
        saved=load_saved_model()
        if saved:
            _,meta=saved; st.write(f"Saved best model: **{meta['best_model']}**; holdout weeks began at {meta['test_min_week']}.")
            st.dataframe(pd.DataFrame(meta["metrics"]).T,use_container_width=True)
            st.caption("MAE and RMSE are order-count errors; R² is the holdout coefficient of determination.")
        else: st.info("No evaluation results yet. Train models to calculate actual performance metrics.")
else:
    st.header("About Project")
    st.write("Smart Canteen forecasts meal order demand from the Genpact Food Demand Forecasting dataset to support preparation planning.")
    st.markdown("""**Stack:** Python, Pandas, NumPy, scikit-learn, Streamlit, Plotly, Joblib and Pytest.\n\n**Dataset source:** [Genpact Food Demand Forecasting](https://www.kaggle.com/competitions/food-demand-forecasting)\n\nThe dataset provides historical orders, prices, promotions, meal descriptors and fulfillment center descriptors. It does not include prepared or wasted quantities; waste charts require a separate validated upload.""")
