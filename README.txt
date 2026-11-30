# E-Commerce Sales Forecasting — Live Dashboard

## Run on your Windows laptop

1. Install Python 3.10 or newer.
2. Extract this project ZIP.
3. Open the extracted folder in File Explorer.
4. Click the address bar, type `cmd`, and press Enter.
5. Run:

```bash
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

6. A browser tab opens. Upload your `archive (2)(1).zip` dataset.
7. The dashboard shows historical monthly sales, model metrics, actual-vs-predicted chart, and a three-month forecast.

If `py` is not recognized, use `python` instead.

## Publish a shareable online link

This project can be deployed on Streamlit Community Cloud:
- Push `app.py` and `requirements.txt` to a GitHub repository.
- Sign in to Streamlit Community Cloud using GitHub.
- Create an app, select the repository and `app.py`.
- After deployment, open the generated app URL and upload the dataset ZIP.

Do not upload private customer data. The included Olist dataset is a public sample dataset.

## Method
The dashboard uses delivered orders, sums payment values by order, aggregates monthly sales, creates lag and rolling features, trains Linear Regression, Random Forest and Gradient Boosting, compares MAE/RMSE/R² on a chronological holdout, and recursively forecasts three months.
