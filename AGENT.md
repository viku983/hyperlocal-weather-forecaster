# Hyperlocal Weather Forecaster Agent Documentation

This file contains the structural understanding and architectural overview of the **Hyperlocal Weather Forecaster** project, updated after simplifying the model architecture to focus exclusively on the bias-correction pipeline.

---

## 1. Project Overview

The **Hyperlocal Weather Forecaster** is a Python-based machine learning pipeline designed to perform bias-corrected weather forecasting at a specific localized coordinate. It fetches weather data from multiple APIs (Open-Meteo and WeatherUnion), tracks historical trends in a SQLite database, trains a localized bias-correction model (using XGBoost/Linear regression) to adjust public forecasts for microclimate biases, and provides an interactive visual dashboard for analytics.

---

## 2. Technology Stack

*   **Language:** Python 3
*   **Database:** SQLite ([weather_hyperlocal.db](file:///C:/Users/vivek/hyperlocal-weather-forecaster/weather_hyperlocal.db))
*   **Machine Learning:** `scikit-learn`, `xgboost`, `numpy`, `pandas`
*   **User Interface:** `streamlit`, `matplotlib`
*   **Configuration & Utilities:** `python-dotenv`, `requests`
*   **Operating System Integration:** Windows Task Scheduler integration via `schtasks`

---

## 3. Directory Layout

The codebase is organized as follows:

*   [hyperlocal-weather-forecaster/](file:///C:/Users/vivek/hyperlocal-weather-forecaster)
    *   [.env](file:///C:/Users/vivek/hyperlocal-weather-forecaster/.env) — Project configuration variables (API keys, coordinates)
    *   [.env.example](file:///C:/Users/vivek/hyperlocal-weather-forecaster/.env.example) — Sample environment variables
    *   [requirements.txt](file:///C:/Users/vivek/hyperlocal-weather-forecaster/requirements.txt) — Python dependencies
    *   [weather_hyperlocal.db](file:///C:/Users/vivek/hyperlocal-weather-forecaster/weather_hyperlocal.db) — SQLite database storing weather records & predictions
    *   [models/](file:///C:/Users/vivek/hyperlocal-weather-forecaster/models) — Serialized ML model files (.pkl)
        *   `bias_correctors.pkl` — Trained models and offsets for bias-correcting public forecasts
    *   [src/](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src) — Main source directory
        *   [app.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/app.py) — Streamlit dashboard definition (Bias-Corrected MOS visualizer)
        *   [main.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/main.py) — CLI entry point (controls bootstrap, train, UI, ingestion)
        *   [setup_scheduler.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/setup_scheduler.py) — Automated Windows scheduled task setup
        *   [data/](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data) — Data loading and ingestion module
            *   [db.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/db.py) — SQLite schema initialization and connection helpers
            *   [historical_loader.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/historical_loader.py) — Bootstraps historical data via Open-Meteo
            *   [ingest_weather.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/ingest_weather.py) — Hourly ingestion from WeatherUnion/Open-Meteo APIs
        *   [ml/](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml) — Machine Learning model pipelines
            *   [features.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/features.py) — Time encoding and bias dataset creation pipeline
            *   [train.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/train.py) — Trains bias correctors using aligned forecast vs observation pairs
            *   [predict.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/predict.py) — Predictions and bias correction inference logic
    *   [tests/](file:///C:/Users/vivek/hyperlocal-weather-forecaster/tests) — Verification tests
        *   [test_pipeline.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/tests/test_pipeline.py) — Basic test script for pipeline verification

---

## 4. Key Components and Execution Flow

### Data Ingestion and Storage
1.  **[db.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/db.py)**: Initializes the tables in the database with [init_db](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/db.py#L12) for storing raw observations, weather forecasts, and predictions.
2.  **[historical_loader.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/historical_loader.py)**: Bootstraps the SQLite database with past weather records from Open-Meteo APIs via [bootstrap_historical_data](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/historical_loader.py#L5).
3.  **[ingest_weather.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/ingest_weather.py)**: Interacts with WeatherUnion and Open-Meteo APIs to collect real-time observation and forecast metrics periodically via [ingest_now](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/data/ingest_weather.py#L155).

### Automation and Scheduling
*   **[setup_scheduler.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/setup_scheduler.py)**: Registers a task named `HyperlocalWeatherIngest` in the Windows Task Scheduler (`schtasks`) to automatically run the ingestion CLI (`--ingest`) every 30 minutes, ensuring the local dataset remains fresh.

### Machine Learning Core (Bias Correction)
1.  **[features.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/features.py)**: Formats datasets, encodes cyclical time features, and pairs forecasts with actual observations to construct training datasets for the bias correctors.
2.  **[train.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/train.py)**: Fits bias correction models (Model Output Statistics) comparing raw Open-Meteo forecasts with WeatherUnion live actual observations using [train_bias_correctors](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/train.py#L117).
3.  **[predict.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/predict.py)**: Loads the serialized bias correction model (`models/bias_correctors.pkl`) and applies real-time calibrations to raw forecasts via [run_hyperlocal_bias_correction](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/ml/predict.py#L56).

---

## 5. Usage

Run commands via the CLI entry point [main.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/src/main.py):

```bash
# 1. Bootstrap historical data
python src/main.py --bootstrap --start-date 2025-01-01

# 2. Perform live ingestion
python src/main.py --ingest

# 3. Train all bias correction models
python src/main.py --train

# 4. Launch the Streamlit dashboard
python src/main.py --ui
```

---

## 6. Key Learnings & Frontend Serialization

### Streamlit & Plotly Serialization Issues
*   **The Problem:** Streamlit applications utilizing Plotly charts inside layout containers (like tabs) can experience silent frontend React rendering crashes. If Python-side pandas data contains high-precision datetimes (e.g., `datetime64[us]` or `datetime64[ns]`) or custom numpy arrays of PyDateTime objects, the serialized Arrow/JSON payload can fail to parse in the browser, throwing Javascript exceptions (e.g., `TypeError: Cannot read properties of null (reading 'indexOf')`) and preventing subsequent DOM elements from rendering.
*   **The Solution:** 
    1.  Convert datetimes to ISO 8601 string formats (e.g., `%Y-%m-%d %H:%M:%S`) in the chart's `x` parameter. Plotly JS natively parses these strings as timeline axes without type matching issues.
    2.  Cast all numeric plotting columns to standard Python float/float64 (`.astype(float)`) before rendering, ensuring compatibility with Streamlit's Arrow data serialization.

### Hover Alignment (Unified Tooltip)
*   **Hourly vs Half-Hourly Observations:** The public forecast runs on hourly intervals, whereas WeatherUnion observations report on 30-minute intervals. 
*   **Linear Resampling:** Resampling the forecast dataframe to a `30min` grid and interpolating numeric variables (`interpolate(method="linear")`) fills in half-hourly intervals.
*   **Alignment:** When string-based coordinates are mapped in Plotly's unified hovermode (`hovermode="x unified"`), the tooltip aligns all lines together on both the hourly and half-hourly ticks without gaps.

---

## 7. Testing Methodology & Diagnostic Tools

To verify visual layout, data alignment, and interactive behaviors, the following test and diagnostic scripts are located in the [tests/](file:///C:/Users/vivek/hyperlocal-weather-forecaster/tests) directory.

### UI Verification Tests (Playwright)
These scripts must run in **headed mode** (`headless=False`) with a **maximized window** context (`--start-maximized` and `no_viewport=True`) to correctly render and capture the full screen.

*   **[tests/test_streamlit_playwright.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/tests/test_streamlit_playwright.py)**: Loads the Streamlit page at `http://localhost:8501`, monitors the browser console/page errors, and writes a fullscreen screenshot and raw HTML body file.
    *   *Usage:*
        ```bash
        python tests/test_streamlit_playwright.py
        ```
    *   *Outputs:* `tests/screenshot.png`, `tests/page_body_full.html`

*   **[tests/test_playwright_hover.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/tests/test_playwright_hover.py)**: Simulates a user hovering over the Plotly canvas to verify the unified tooltip displays all three weather datasets (Forecast, Calibrated Local prediction, and WeatherUnion Actuals) on half-hourly ticks.
    *   *Usage:*
        ```bash
        python tests/test_playwright_hover.py
        ```
    *   *Outputs:* `tests/screenshot_hover.png`

### Data & Serialization Diagnostic Scripts

*   **[tests/test_plotly_serialization.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/tests/test_plotly_serialization.py)**: Extracts DB values and runs the Plotly figure JSON exporter (`plotly.io.to_json`) directly to verify there are no serialization failures in the python-side schema formatting.
    *   *Usage:*
        ```bash
        python tests/test_plotly_serialization.py
        ```

*   **[tests/test_app_data.py](file:///C:/Users/vivek/hyperlocal-weather-forecaster/tests/test_app_data.py)**: Executes the data loading, deduplication, bias correction, and 30-minute resampling logic to print the shape, datatypes, and any null counts of the resampled DataFrame.
    *   *Usage:*
        ```bash
        python tests/test_app_data.py
        ```
