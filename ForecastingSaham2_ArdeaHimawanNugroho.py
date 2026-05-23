"""
Forecasting Saham Konglomerat Indonesia - Improvement Task 1
================================================================

Fitur improvement yang digunakan HANYA sesuai catatan yang dilingkari:
1. Harga  -> Close price
2. RPO    -> Relative Price Oscillator, didefinisikan sebagai ((Harga - MA) / MA) * 100
3. Zigzag -> arah swing harga sederhana berbasis threshold perubahan harga
4. MA     -> Moving Average

Catatan penting:
- Data diambil dari Yahoo Finance dengan ketentuan period='1mo' dan interval='1d'.
- File ini dibuat terpisah dari script sebelumnya.
- Dengan data 1 bulan harian, jumlah observasi kecil. Karena itu model dibuat relatif sederhana.
- Output: Excel + grafik chart per saham.
"""

import os
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

warnings.filterwarnings("ignore")


# ============================================================
# 1. KONFIGURASI EKSPERIMEN
# ============================================================

# Saham-saham konglomerat Indonesia. Silakan ubah sesuai kebutuhan.
TICKERS: Dict[str, str] = {
    "BBCA.JK": "Bank Central Asia / Djarum Group",
    "BREN.JK": "Barito Renewables / Prajogo Pangestu",
    "BRPT.JK": "Barito Pacific / Prajogo Pangestu",
    "TPIA.JK": "Chandra Asri Pacific / Barito Group",
    "BYAN.JK": "Bayan Resources / Low Tuck Kwong",
    "DSSA.JK": "Dian Swastatika Sentosa / Sinar Mas Group",
    "ADRO.JK": "Adaro Energy Indonesia / Garibaldi Thohir Group",
}

PERIOD = "1mo"
INTERVAL = "1d"

# Jumlah hari test dan horizon forecast.
TEST_SIZE = 5
FORECAST_DAYS = 5

# Sequence 4 hari karena di papan tertulis indikasi "4-sequence".
# Namun fitur di dalam sequence tetap hanya: Harga, RPO, Zigzag, MA.
SEQUENCE_LENGTH = 4

# Parameter indikator.
MA_WINDOW = 5
ZIGZAG_THRESHOLD = 0.02  # 2%; bisa diubah menjadi 0.01 atau 0.03 jika perlu.

OUTPUT_DIR = "output_forecasting2"
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)


# ============================================================
# 2. DOWNLOAD DATA YAHOO FINANCE
# ============================================================

def download_stock_data(ticker: str) -> pd.DataFrame:
    """Ambil data OHLCV dari Yahoo Finance, lalu gunakan Close dan Volume."""
    df = yf.download(
        ticker,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise ValueError(f"Data kosong untuk ticker {ticker}")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    required_cols = ["Close"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Kolom {col} tidak tersedia untuk ticker {ticker}")

    df = df.dropna(subset=["Close"]).copy()
    df["Close"] = df["Close"].astype(float)

    if len(df) < 12:
        raise ValueError(f"Data {ticker} terlalu sedikit: {len(df)} observasi")

    return df


# ============================================================
# 3. INDIKATOR: HARGA, RPO, ZIGZAG, MA
# ============================================================

def compute_ma(history: List[float], window: int = MA_WINDOW) -> float:
    """Moving Average dari histori harga terakhir."""
    arr = np.array(history, dtype=float)
    if len(arr) == 0:
        return np.nan
    return float(np.mean(arr[-min(window, len(arr)):]))


def compute_rpo(price: float, ma_value: float) -> float:
    """
    RPO didefinisikan sebagai Relative Price Oscillator:
        RPO = ((Harga - MA) / MA) * 100

    Jika definisi RPO dari dosen berbeda, cukup ubah fungsi ini.
    """
    if ma_value == 0 or np.isnan(ma_value):
        return 0.0
    return float(((price - ma_value) / ma_value) * 100.0)


def compute_zigzag_direction(history: List[float], threshold: float = ZIGZAG_THRESHOLD) -> int:
    """
    Zigzag sederhana berbasis arah swing harga.

    Output:
        1  = up swing
       -1  = down swing
        0  = belum ada swing signifikan

    Logika:
    - Mulai dari harga pertama sebagai pivot.
    - Jika harga naik >= threshold dari pivot, arah menjadi 1.
    - Jika harga turun <= threshold dari pivot, arah menjadi -1.
    - Pivot diperbarui ketika swing signifikan terjadi.
    """
    arr = np.array(history, dtype=float)
    if len(arr) < 2:
        return 0

    pivot = arr[0]
    direction = 0

    for price in arr[1:]:
        if pivot == 0:
            pivot = price
            continue

        change = (price - pivot) / pivot

        if change >= threshold:
            direction = 1
            pivot = price
        elif change <= -threshold:
            direction = -1
            pivot = price

    return int(direction)


def compute_feature_at_history(history: List[float]) -> List[float]:
    """
    Menghasilkan 4 fitur utama dari histori sampai satu titik waktu:
    [Harga, RPO, Zigzag, MA]
    """
    price = float(history[-1])
    ma_value = compute_ma(history, MA_WINDOW)
    rpo_value = compute_rpo(price, ma_value)
    zigzag_value = compute_zigzag_direction(history, ZIGZAG_THRESHOLD)

    return [price, rpo_value, zigzag_value, ma_value]


def make_feature_table(close_series: pd.Series) -> pd.DataFrame:
    """Tabel indikator harian untuk inspeksi, bukan untuk training langsung."""
    values = close_series.values.astype(float)
    rows = []

    for i in range(len(values)):
        history = list(values[:i + 1])
        price, rpo, zigzag, ma = compute_feature_at_history(history)
        rows.append({
            "Date": close_series.index[i],
            "Harga_Close": price,
            "RPO": rpo,
            "Zigzag": zigzag,
            "MA": ma,
        })

    return pd.DataFrame(rows)


# ============================================================
# 4. SUPERVISED DATASET BERBASIS 4-SEQUENCE
# ============================================================

def build_sequence_features(history: List[float], sequence_length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """
    Membuat fitur sequence dari beberapa hari terakhir.

    Untuk setiap hari dalam sequence, fitur yang dipakai hanya:
    Harga, RPO, Zigzag, MA.

    Contoh dengan sequence_length=4:
        day t-4: Harga, RPO, Zigzag, MA
        day t-3: Harga, RPO, Zigzag, MA
        day t-2: Harga, RPO, Zigzag, MA
        day t-1: Harga, RPO, Zigzag, MA

    Total fitur = 4 hari x 4 fitur = 16 fitur.
    """
    if len(history) < sequence_length:
        raise ValueError("History lebih pendek daripada sequence_length")

    features = []
    start_idx = len(history) - sequence_length

    for idx in range(start_idx, len(history)):
        sub_history = history[:idx + 1]
        features.extend(compute_feature_at_history(sub_history))

    return np.array(features, dtype=float)


def make_supervised_dataset(close_series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """
    Target adalah harga Close hari ke-t.
    Fitur adalah 4-sequence dari hari-hari sebelum t.
    """
    values = close_series.values.astype(float)
    X, y = [], []

    for i in range(SEQUENCE_LENGTH, len(values)):
        history_until_previous_day = list(values[:i])
        feature_vector = build_sequence_features(history_until_previous_day, SEQUENCE_LENGTH)
        target = values[i]

        X.append(feature_vector)
        y.append(target)

    return np.array(X), np.array(y)


# ============================================================
# 5. MODEL DAN EVALUASI
# ============================================================

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Hitung MAE, RMSE, dan MAPE."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_%": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
    }


def get_model_factories() -> Dict[str, object]:
    """
    Model dibuat sederhana karena data 1 bulan harian relatif kecil.
    Fitur improvement tetap hanya Harga, RPO, Zigzag, dan MA.
    """
    return {
        "Ridge Regression": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=2,
            random_state=42,
        ),
        "Gradient Boosting": lambda: GradientBoostingRegressor(
            n_estimators=80,
            learning_rate=0.05,
            max_depth=2,
            random_state=42,
        ),
    }


def walk_forward_test(model, train_close: pd.Series, test_close: pd.Series) -> np.ndarray:
    """
    Evaluasi time-series dengan walk-forward.
    Prediksi test dibuat dari histori sebelumnya, lalu aktual test dimasukkan ke history.
    """
    X_train, y_train = make_supervised_dataset(train_close)
    model.fit(X_train, y_train)

    history = list(train_close.values.astype(float))
    predictions = []

    for actual_value in test_close.values.astype(float):
        x_next = build_sequence_features(history, SEQUENCE_LENGTH).reshape(1, -1)
        pred = float(model.predict(x_next)[0])
        predictions.append(pred)

        # Untuk evaluasi test, gunakan nilai aktual setelah prediksi dibuat.
        history.append(float(actual_value))

    return np.array(predictions, dtype=float)


def recursive_forecast(model, full_close: pd.Series, horizon: int) -> np.ndarray:
    """
    Forecast masa depan secara recursive.
    Prediksi hari berikutnya akan dipakai sebagai input untuk hari setelahnya.
    """
    X_full, y_full = make_supervised_dataset(full_close)
    model.fit(X_full, y_full)

    history = list(full_close.values.astype(float))
    forecasts = []

    for _ in range(horizon):
        x_next = build_sequence_features(history, SEQUENCE_LENGTH).reshape(1, -1)
        pred = float(model.predict(x_next)[0])
        forecasts.append(pred)
        history.append(pred)

    return np.array(forecasts, dtype=float)


# ============================================================
# 6. UTILITAS OUTPUT
# ============================================================

def make_future_dates(last_date, horizon: int) -> pd.DatetimeIndex:
    """Tanggal business day sederhana; belum memperhitungkan hari libur BEI."""
    return pd.bdate_range(start=last_date + pd.offsets.BDay(1), periods=horizon)


def save_chart(
    ticker: str,
    company: str,
    close_series: pd.Series,
    test_close: pd.Series,
    best_model_name: str,
    test_pred: np.ndarray,
    future_dates: pd.DatetimeIndex,
    future_pred: np.ndarray,
) -> str:
    """Simpan grafik aktual, prediksi test, dan forecast."""
    plt.figure(figsize=(12, 5))
    plt.plot(close_series.index, close_series.values, label="Actual Close")
    plt.plot(test_close.index, test_pred, linestyle="--", marker="o", label=f"Test Prediction - {best_model_name}")
    plt.plot(future_dates, future_pred, linestyle="--", marker="o", label=f"Forecast - {best_model_name}")

    plt.title(f"{ticker} | {company} | Best Model: {best_model_name}")
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.grid(True, linestyle=":")
    plt.legend()

    filename = f"{ticker.replace('.', '_')}_{best_model_name.replace(' ', '_')}.png"
    filepath = os.path.join(CHART_DIR, filename)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()

    return filepath


# ============================================================
# 7. MAIN PROGRAM
# ============================================================

def main() -> None:
    all_prices = []
    all_features = []
    all_metrics = []
    all_forecasts = []
    all_summary = []

    model_factories = get_model_factories()

    for ticker, company in TICKERS.items():
        print(f"\nMemproses {ticker} - {company}")

        try:
            df = download_stock_data(ticker)
        except Exception as e:
            print(f"  SKIP: {e}")
            continue

        close_series = df["Close"].copy()
        n_obs = len(close_series)

        test_size = min(TEST_SIZE, max(2, int(round(n_obs * 0.2))))
        train_close = close_series.iloc[:-test_size]
        test_close = close_series.iloc[-test_size:]

        if len(train_close) <= SEQUENCE_LENGTH + 5:
            print(f"  SKIP: data training terlalu pendek. N={n_obs}")
            continue

        # Sheet daily_prices
        price_df = pd.DataFrame({
            "Ticker": ticker,
            "Company": company,
            "Date": close_series.index,
            "Close": close_series.values,
        })
        all_prices.append(price_df)

        # Sheet feature_table: hanya Harga, RPO, Zigzag, MA.
        feature_df = make_feature_table(close_series)
        feature_df.insert(0, "Company", company)
        feature_df.insert(0, "Ticker", ticker)
        all_features.append(feature_df)

        results = {}

        for model_name, factory in model_factories.items():
            try:
                model_for_test = factory()
                test_pred = walk_forward_test(model_for_test, train_close, test_close)
                metrics = calculate_metrics(test_close.values, test_pred)

                model_for_forecast = factory()
                future_pred = recursive_forecast(model_for_forecast, close_series, FORECAST_DAYS)

                results[model_name] = {
                    "test_pred": test_pred,
                    "future_pred": future_pred,
                    "metrics": metrics,
                }

                all_metrics.append({
                    "Ticker": ticker,
                    "Company": company,
                    "Model": model_name,
                    "Feature_Set": "Harga + RPO + Zigzag + MA",
                    "Sequence_Length": SEQUENCE_LENGTH,
                    "MA_Window": MA_WINDOW,
                    "Zigzag_Threshold": ZIGZAG_THRESHOLD,
                    "N_Obs": n_obs,
                    "Train_Size": len(train_close),
                    "Test_Size": len(test_close),
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MAPE_%": metrics["MAPE_%"],
                })

            except Exception as e:
                print(f"  Model gagal: {model_name} | {e}")

        if not results:
            print("  Semua model gagal untuk ticker ini.")
            continue

        # Pilih model terbaik berdasarkan RMSE terkecil.
        best_model_name = min(results.keys(), key=lambda name: results[name]["metrics"]["RMSE"])
        best_result = results[best_model_name]
        print(f"  Best Model: {best_model_name}")

        future_dates = make_future_dates(close_series.index[-1], FORECAST_DAYS)
        chart_path = save_chart(
            ticker=ticker,
            company=company,
            close_series=close_series,
            test_close=test_close,
            best_model_name=best_model_name,
            test_pred=best_result["test_pred"],
            future_dates=future_dates,
            future_pred=best_result["future_pred"],
        )

        for date, pred in zip(future_dates, best_result["future_pred"]):
            all_forecasts.append({
                "Ticker": ticker,
                "Company": company,
                "Best_Model": best_model_name,
                "Feature_Set": "Harga + RPO + Zigzag + MA",
                "Forecast_Date": date,
                "Forecast_Close": pred,
                "Last_Actual_Date": close_series.index[-1],
                "Last_Actual_Close": close_series.iloc[-1],
            })

        all_summary.append({
            "Ticker": ticker,
            "Company": company,
            "Best_Model": best_model_name,
            "Feature_Set": "Harga + RPO + Zigzag + MA",
            "Best_MAE": best_result["metrics"]["MAE"],
            "Best_RMSE": best_result["metrics"]["RMSE"],
            "Best_MAPE_%": best_result["metrics"]["MAPE_%"],
            "Chart_Path": chart_path,
        })

    output_excel = os.path.join(OUTPUT_DIR, "hasil_forecasting2")

    with pd.ExcelWriter(output_excel, engine="openpyxl") as writer:
        if all_prices:
            pd.concat(all_prices, ignore_index=True).to_excel(writer, sheet_name="daily_prices", index=False)

        if all_features:
            pd.concat(all_features, ignore_index=True).to_excel(writer, sheet_name="feature_table", index=False)

        if all_metrics:
            pd.DataFrame(all_metrics).sort_values(["Ticker", "RMSE"]).to_excel(
                writer, sheet_name="model_metrics", index=False
            )

        if all_forecasts:
            pd.DataFrame(all_forecasts).to_excel(writer, sheet_name="best_forecasts", index=False)

        if all_summary:
            pd.DataFrame(all_summary).to_excel(writer, sheet_name="summary", index=False)

    print("\nSelesai.")
    print(f"File Excel tersimpan di: {output_excel}")
    print(f"Folder chart tersimpan di: {CHART_DIR}")


if __name__ == "__main__":
    main()