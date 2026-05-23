import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

warnings.filterwarnings("ignore")


# ============================================================
# 1. KONFIGURASI EKSPERIMEN
# ============================================================

TICKERS = {
    "BBCA.JK": "BBCA",
    "BREN.JK": "BREN",
    "BRPT.JK": "BRPT",
    "TPIA.JK": "TPIA",
    "BYAN.JK": "BYAN",
    "DSSA.JK": "DSSA",
    "ADRO.JK": "ADRO",
}

PERIOD = "1mo"
INTERVAL = "1d"

TEST_SIZE = 5          # sekitar 5 hari bursa terakhir
FORECAST_DAYS = 5      # forecast 5 hari bursa ke depan
LAGS = 3               # lag untuk SVR dan KNN

OUTPUT_DIR = "output_forecasting"
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)


# ============================================================
# 2. DOWNLOAD DATA
# ============================================================

def download_close_price(ticker):
    df = yf.download(
        ticker,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise ValueError(f"Data kosong untuk {ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna().astype(float)

    if len(close) < 12:
        raise ValueError(f"Data {ticker} terlalu sedikit: {len(close)} observasi")

    close.name = "Close"
    return close


# ============================================================
# 3. METRIK EVALUASI
# ============================================================

def calculate_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE_%": mean_absolute_percentage_error(y_true, y_pred) * 100,
    }


# ============================================================
# 4. NAIVE FORECAST
# ============================================================

def run_naive(train, test, full_series, horizon):
    test_pred = []
    last_value = train.iloc[-1]

    for actual in test.values:
        test_pred.append(last_value)
        last_value = actual

    future_pred = [full_series.iloc[-1]] * horizon

    return np.array(test_pred), np.array(future_pred)


# ============================================================
# 5. HOLT LINEAR TREND
# ============================================================

def run_holt_linear(train, test, full_series, horizon):
    model = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=False,
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)

    test_pred = model.forecast(len(test))

    final_model = ExponentialSmoothing(
        full_series,
        trend="add",
        damped_trend=False,
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)

    future_pred = final_model.forecast(horizon)

    return np.array(test_pred), np.array(future_pred)


# ============================================================
# 6. DAMPED HOLT TREND
# ============================================================

def run_damped_holt(train, test, full_series, horizon):
    model = ExponentialSmoothing(
        train,
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)

    test_pred = model.forecast(len(test))

    final_model = ExponentialSmoothing(
        full_series,
        trend="add",
        damped_trend=True,
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)

    future_pred = final_model.forecast(horizon)

    return np.array(test_pred), np.array(future_pred)


# ============================================================
# 7. THETA MODEL
# ============================================================

def run_theta(train, test, full_series, horizon):
    # ThetaModel lebih aman memakai RangeIndex untuk data pendek.
    train_theta = pd.Series(train.values)
    full_theta = pd.Series(full_series.values)

    model = ThetaModel(train_theta, deseasonalize=False).fit()
    test_pred = model.forecast(len(test))

    final_model = ThetaModel(full_theta, deseasonalize=False).fit()
    future_pred = final_model.forecast(horizon)

    return np.array(test_pred), np.array(future_pred)


# ============================================================
# 8. FEATURE ENGINEERING UNTUK SVR DAN KNN
# ============================================================

def build_features(history, lags):
    h = np.array(history, dtype=float)

    lag_values = [h[-i] for i in range(1, lags + 1)]

    if len(h) >= 2 and h[-2] != 0:
        return_1 = (h[-1] / h[-2]) - 1
    else:
        return_1 = 0.0

    last_window = h[-min(3, len(h)):]
    ma_3 = np.mean(last_window)
    std_3 = np.std(last_window)

    features = lag_values + [return_1, ma_3, std_3]
    return np.array(features).reshape(1, -1)


def make_supervised_dataset(series, lags):
    values = series.values.astype(float)

    X, y = [], []

    for i in range(lags, len(values)):
        history = values[:i]
        target = values[i]

        X.append(build_features(history, lags).flatten())
        y.append(target)

    return np.array(X), np.array(y)


def run_ml_forecaster(model_factory, train, test, full_series, horizon, lags):
    X_train, y_train = make_supervised_dataset(train, lags)

    if len(y_train) < 5:
        raise ValueError("Training data terlalu sedikit untuk model machine learning")

    model = model_factory()
    model.fit(X_train, y_train)

    history = list(train.values.astype(float))
    test_pred = []

    for actual in test.values.astype(float):
        x_next = build_features(history, lags)
        pred = float(model.predict(x_next)[0])

        test_pred.append(pred)
        history.append(actual)

    X_full, y_full = make_supervised_dataset(full_series, lags)

    final_model = model_factory()
    final_model.fit(X_full, y_full)

    future_history = list(full_series.values.astype(float))
    future_pred = []

    for _ in range(horizon):
        x_next = build_features(future_history, lags)
        pred = float(final_model.predict(x_next)[0])

        future_pred.append(pred)
        future_history.append(pred)

    return np.array(test_pred), np.array(future_pred)


# ============================================================
# 9. SVR
# ============================================================

def run_svr(train, test, full_series, horizon, lags):
    def model_factory():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.01, gamma="scale")),
        ])

    return run_ml_forecaster(
        model_factory=model_factory,
        train=train,
        test=test,
        full_series=full_series,
        horizon=horizon,
        lags=lags,
    )


# ============================================================
# 10. KNN REGRESSOR
# ============================================================

def run_knn(train, test, full_series, horizon, lags):
    n_neighbors = min(3, max(1, len(train) - lags))

    def model_factory():
        return Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(
                n_neighbors=n_neighbors,
                weights="distance",
            )),
        ])

    return run_ml_forecaster(
        model_factory=model_factory,
        train=train,
        test=test,
        full_series=full_series,
        horizon=horizon,
        lags=lags,
    )


# ============================================================
# 11. TANGGAL FORECAST
# ============================================================

def make_future_dates(last_date, horizon):
    return pd.bdate_range(
        start=last_date + pd.offsets.BDay(1),
        periods=horizon,
    )


# ============================================================
# 12. VISUALISASI
# ============================================================

def save_chart(ticker, name, series, test, best_model, test_pred, future_dates, future_pred):
    plt.figure(figsize=(12, 5))

    plt.plot(series.index, series.values, label="Actual Close")
    plt.plot(test.index, test_pred, linestyle="--", marker="o", label=f"Test Prediction - {best_model}")
    plt.plot(future_dates, future_pred, linestyle="--", marker="o", label=f"Future Forecast - {best_model}")

    plt.title(f"{ticker} - {name} | Best Model: {best_model}")
    plt.xlabel("Date")
    plt.ylabel("Adjusted Close Price")
    plt.legend()
    plt.grid(True, linestyle=":")

    file_name = f"{ticker.replace('.', '_')}_{best_model.replace(' ', '_')}.png"
    path = os.path.join(CHART_DIR, file_name)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

    return path


# ============================================================
# 13. MAIN EXPERIMENT
# ============================================================

def main():
    all_prices = []
    all_metrics = []
    all_forecasts = []
    all_summary = []

    for ticker, name in TICKERS.items():
        print(f"\nMemproses {ticker} - {name}")

        try:
            series = download_close_price(ticker)
        except Exception as e:
            print(f"  SKIP: {e}")
            continue

        n = len(series)
        test_size = min(TEST_SIZE, max(2, int(round(n * 0.2))))

        if n - test_size <= LAGS + 5:
            print(f"  SKIP: data terlalu pendek setelah split. N={n}")
            continue

        train = series.iloc[:-test_size]
        test = series.iloc[-test_size:]

        price_df = pd.DataFrame({
            "Ticker": ticker,
            "Name": name,
            "Date": series.index,
            "Close": series.values,
        })
        all_prices.append(price_df)

        results = {}

        model_functions = {
            "Naive Forecast": lambda: run_naive(train, test, series, FORECAST_DAYS),
            "Holt Linear Trend": lambda: run_holt_linear(train, test, series, FORECAST_DAYS),
            "Damped Holt Trend": lambda: run_damped_holt(train, test, series, FORECAST_DAYS),
            "Theta Model": lambda: run_theta(train, test, series, FORECAST_DAYS),
            "SVR RBF": lambda: run_svr(train, test, series, FORECAST_DAYS, LAGS),
            "KNN Regressor": lambda: run_knn(train, test, series, FORECAST_DAYS, LAGS),
        }

        for model_name, function_call in model_functions.items():
            try:
                test_pred, future_pred = function_call()

                metrics = calculate_metrics(test.values, test_pred)

                results[model_name] = {
                    "test_pred": test_pred,
                    "future_pred": future_pred,
                    "metrics": metrics,
                }

                all_metrics.append({
                    "Ticker": ticker,
                    "Name": name,
                    "Model": model_name,
                    "N_Obs": n,
                    "Train_Size": len(train),
                    "Test_Size": len(test),
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MAPE_%": metrics["MAPE_%"],
                })

            except Exception as e:
                print(f"  Model gagal: {model_name} | {e}")

        if not results:
            print("  Semua model gagal.")
            continue

        metric_temp = pd.DataFrame([
            {
                "Model": model_name,
                "RMSE": result["metrics"]["RMSE"],
                "MAE": result["metrics"]["MAE"],
                "MAPE_%": result["metrics"]["MAPE_%"],
            }
            for model_name, result in results.items()
        ])

        best_row = metric_temp.sort_values("RMSE").iloc[0]
        best_model = best_row["Model"]
        best_result = results[best_model]

        print(f"  Best Model: {best_model}")

        future_dates = make_future_dates(series.index[-1], FORECAST_DAYS)

        for date, pred in zip(future_dates, best_result["future_pred"]):
            all_forecasts.append({
                "Ticker": ticker,
                "Name": name,
                "Best_Model": best_model,
                "Forecast_Date": date,
                "Forecast_Close": pred,
                "Last_Actual_Date": series.index[-1],
                "Last_Actual_Close": series.iloc[-1],
            })

        chart_path = save_chart(
            ticker=ticker,
            name=name,
            series=series,
            test=test,
            best_model=best_model,
            test_pred=best_result["test_pred"],
            future_dates=future_dates,
            future_pred=best_result["future_pred"],
        )

        all_summary.append({
            "Ticker": ticker,
            "Name": name,
            "Best_Model": best_model,
            "Best_MAE": best_result["metrics"]["MAE"],
            "Best_RMSE": best_result["metrics"]["RMSE"],
            "Best_MAPE_%": best_result["metrics"]["MAPE_%"],
            "Chart_Path": chart_path,
        })

    output_excel = os.path.join(OUTPUT_DIR, "hasil_forecasting.xlsx")

    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        if all_prices:
            pd.concat(all_prices, ignore_index=True).to_excel(
                writer,
                sheet_name="daily_prices",
                index=False,
            )

        if all_metrics:
            pd.DataFrame(all_metrics).sort_values(
                ["Ticker", "RMSE"]
            ).to_excel(
                writer,
                sheet_name="model_metrics",
                index=False,
            )

        if all_forecasts:
            pd.DataFrame(all_forecasts).to_excel(
                writer,
                sheet_name="best_forecasts",
                index=False,
            )

        if all_summary:
            pd.DataFrame(all_summary).to_excel(
                writer,
                sheet_name="summary",
                index=False,
            )

    print("\nSelesai.")
    print(f"File Excel: {output_excel}")
    print(f"Folder chart: {CHART_DIR}")


if __name__ == "__main__":
    main()