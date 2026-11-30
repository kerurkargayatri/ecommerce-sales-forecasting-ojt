import streamlit as st
import pandas as pd
import numpy as np
import zipfile, io
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="E-Commerce Sales Forecasting", page_icon="📈", layout="wide")

st.markdown("""
<style>
.main {background-color:#f7f9fc;}
.block-container {padding-top:1.5rem;}
h1,h2,h3 {color:#17324d;}
[data-testid="stMetric"] {background:white;padding:16px;border-radius:12px;border:1px solid #e7edf5;}
</style>
""", unsafe_allow_html=True)

st.title("E-Commerce Sales Forecasting")
st.caption("OJT Project | Gayatri Suresh Kerurkar | Roll No. 96")
st.write("Upload the Olist dataset ZIP file to analyse historical monthly sales, compare ML models, and forecast the next three months.")

uploaded = st.file_uploader("Upload Olist dataset ZIP", type=["zip"])

@st.cache_data
def load_data(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())
        required = {"olist_orders_dataset.csv", "olist_order_payments_dataset.csv"}
        missing = required - names
        if missing:
            raise ValueError("ZIP is missing: " + ", ".join(sorted(missing)))
        orders = pd.read_csv(zf.open("olist_orders_dataset.csv"))
        payments = pd.read_csv(zf.open("olist_order_payments_dataset.csv"))
    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    delivered = orders[orders["order_status"].eq("delivered")].copy()
    merged = delivered.merge(payments.groupby("order_id", as_index=False)["payment_value"].sum(),
                             on="order_id", how="inner")
    merged = merged.dropna(subset=["order_purchase_timestamp"])
    monthly = (merged.set_index("order_purchase_timestamp")["payment_value"]
               .resample("MS").sum().rename("sales").to_frame())
    monthly = monthly[monthly["sales"] > 0]
    return monthly, len(orders), len(delivered), len(merged)

def make_features(series):
    df = pd.DataFrame({"sales": series})
    df["lag_1"] = df["sales"].shift(1)
    df["lag_2"] = df["sales"].shift(2)
    df["lag_3"] = df["sales"].shift(3)
    df["rolling_3"] = df["sales"].shift(1).rolling(3).mean()
    return df.dropna()

if uploaded:
    try:
        monthly, total_orders, delivered_orders, merged_orders = load_data(uploaded.getvalue())
        if len(monthly) < 8:
            st.error("Not enough monthly records to train and test the forecasting models.")
            st.stop()

        st.success("Dataset loaded and processed successfully.")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Orders in dataset", f"{total_orders:,}")
        c2.metric("Delivered orders", f"{delivered_orders:,}")
        c3.metric("Orders used", f"{merged_orders:,}")
        c4.metric("Months analysed", f"{len(monthly):,}")

        st.subheader("1. Historical Monthly Sales")
        hist = monthly.reset_index()
        hist.columns = ["Month","Sales"]
        fig = px.line(hist, x="Month", y="Sales", markers=True,
                      title="Monthly sales from delivered orders")
        fig.update_layout(yaxis_title="Sales value", xaxis_title="Month")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("2. Machine Learning Model Comparison")
        feat = make_features(monthly["sales"])
        if len(feat) < 5:
            st.error("Not enough records after creating lag features.")
            st.stop()
        X = feat.drop(columns=["sales"])
        y = feat["sales"]
        split = max(1, int(len(feat)*0.8))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]
        if len(X_test) == 0:
            st.error("Not enough test records. Add more historical data.")
            st.stop()

        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=250, random_state=42, min_samples_leaf=2),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42)
        }
        rows=[]
        fitted={}
        for name, model in models.items():
            model.fit(X_train, y_train)
            pred=model.predict(X_test)
            rows.append({
                "Model":name,
                "MAE":mean_absolute_error(y_test,pred),
                "RMSE":np.sqrt(mean_squared_error(y_test,pred)),
                "R²":r2_score(y_test,pred)
            })
            fitted[name]=model
        results=pd.DataFrame(rows).sort_values("RMSE")
        st.dataframe(results.style.format({"MAE":"{:,.2f}","RMSE":"{:,.2f}","R²":"{:.3f}"}),
                     use_container_width=True, hide_index=True)
        best_name=results.iloc[0]["Model"]
        st.info(f"Lowest RMSE on this chronological test split: **{best_name}**")

        chosen=st.selectbox("Select model for forecast", list(models.keys()), index=list(models.keys()).index(best_name))
        st.subheader("3. Actual vs Predicted Sales")
        pred=fitted[chosen].predict(X_test)
        compare=pd.DataFrame({"Month":y_test.index, "Actual":y_test.values, "Predicted":pred})
        compare_long=compare.melt(id_vars="Month", var_name="Series", value_name="Sales")
        fig2=px.line(compare_long,x="Month",y="Sales",color="Series",markers=True,
                     title=f"Actual vs predicted — {chosen}")
        st.plotly_chart(fig2,use_container_width=True)

        st.subheader("4. Next Three Months Forecast")
        model=models[chosen]
        history=list(monthly["sales"].astype(float).values)
        future=[]
        future_dates=pd.date_range(monthly.index[-1]+pd.offsets.MonthBegin(1), periods=3, freq="MS")
        for dt in future_dates:
            row=pd.DataFrame([{
                "lag_1":history[-1],
                "lag_2":history[-2],
                "lag_3":history[-3],
                "rolling_3":float(np.mean(history[-3:]))
            }])
            value=float(model.predict(row)[0])
            value=max(0.0,value)
            future.append(value)
            history.append(value)
        forecast=pd.DataFrame({"Month":future_dates,"Forecast Sales":future})
        st.dataframe(forecast.style.format({"Forecast Sales":"{:,.2f}"}),use_container_width=True,hide_index=True)
        combined=pd.concat([
            pd.DataFrame({"Month":monthly.index,"Sales":monthly["sales"].values,"Type":"Historical"}),
            pd.DataFrame({"Month":future_dates,"Sales":future,"Type":"Forecast"})
        ])
        fig3=px.line(combined,x="Month",y="Sales",color="Type",markers=True,
                     title="Historical sales and three-month forecast")
        st.plotly_chart(fig3,use_container_width=True)

        st.caption("Note: Forecast values are model estimates based on the uploaded historical dataset; they are not guaranteed future sales.")
        st.subheader("5. Project Workflow")
        st.write("CSV data → data cleaning → delivered-order filtering → order/payment merge → monthly sales aggregation → lag & rolling features → chronological train/test split → model comparison → forecast.")
    except Exception as e:
        st.error(f"Could not process this ZIP file: {e}")
else:
    st.info("Start by uploading the file archive (2)(1).zip.")
    st.markdown("**Dataset needed:** `olist_orders_dataset.csv` and `olist_order_payments_dataset.csv` (both are included in the Olist ZIP).")
