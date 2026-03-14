# Crude Oil Forecasting

This project now includes:

- **Module 1**: SQLite database setup and live data ingestion
- **Module 2**: preprocessing, feature engineering, splits, scaler, and feature artifacts
- **Module 3**: schema-safe model training, backtesting, evaluation, artifact persistence, and next-day prediction

## Setup

1. Create and activate a Python environment.
2. Install dependencies from `requirements.txt`.
3. Set environment variables:
   - `EIA_API_KEY`
   - `FRED_API_KEY`
4. Run the backfill script to initialize the database and load historical data.

## Running

- Backfill historical data: `python -m src.data_ingestion.backfill`
- Daily prices fetch: `python -m src.data_ingestion.price_fetcher`
- Weekly EIA fetch: `python -m src.data_ingestion.eia_fetcher`
- Monthly macro fetch: `python -m src.data_ingestion.macro_fetcher`
- Build Module 2 feature dataset: `python scripts/build_feature_dataset.py`
- Train and evaluate Module 3 models: `python scripts/train_module3.py`
- Generate/update next-day predictions: `python scripts/generate_predictions.py`
- Database health report: `python scripts/db_health_report.py`
- Tests: `pytest`

## Database schema summary

- `daily_prices`: daily market data for WTI, Brent, USD index, and 10Y treasury.
- `weekly_eia`: weekly petroleum fundamentals.
- `monthly_macro`: monthly macroeconomic indicators and OPEC production.
- `predictions`: model predictions and realized outcomes.
- `model_performance`: rolling evaluation metrics.

## Module 3 schema-safe design

Module 3 is intentionally implemented **without changing the existing database**.

- Rich training outputs are saved as local artifacts in `data/`.
- The `predictions` table stores only fields already present in the schema:
   - `prediction_date`
   - `target_date`
   - `model_name`
   - `predicted_price`
   - `predicted_direction`
   - `confidence_interval_low`
   - `confidence_interval_high`
   - `actual_price`
   - `prediction_error`
- The `model_performance` table stores only:
   - `evaluation_date`
   - `model_name`
   - `rolling_rmse_30d`
   - `rolling_mae_30d`
   - `directional_accuracy_30d`

Additional metrics, backtest outputs, selected features, plots, and model metadata are saved to local files under `data/module3/`.

## Module 3 artifacts

- `data/module3/models.joblib`: trained models bundle
- `data/module3/training_summary.joblib`: compact training/evaluation summary
- `data/module3/backtest_predictions.csv`: per-date backtest predictions
- `data/module3/model_comparison.csv`: model comparison table
- `data/module3/plots/`: saved evaluation plots

## Current EIA coverage note

The EIA v2 integration fetches all configured weekly petroleum series, but they come from multiple v2 routes rather than a single endpoint:

- Stocks: `petroleum/stoc/wstk/data/`
   - `crude_inventories` (`WCESTUS1`)
   - `cushing_inventories` (`WCRSTUS1`)
   - `gasoline_inventories` (`WGTSTUS1`)
   - `distillate_inventories` (`WDISTUS1`)
- Weekly summary: `petroleum/sum/sndw/data/`
   - `production` (`WCRFPUS2`)
- Refinery processing: `petroleum/pnp/wiup/data/`
   - `refinery_utilization` (`WPULEUS3`)
- Weekly movement/trade: `petroleum/move/wkly/data/`
   - `crude_imports` (`WCRIMUS2`)
   - `crude_exports` (`WCREXUS2`)

The fetcher merges all 8 series with an outer join on `report_date`, so earlier dates will correctly contain `NULL` values for series that started later.

## Directory structure

- `config/`: runtime configuration.
- `data/`: SQLite database and backups.
- `src/database/`: connection, schema, and data access layer.
- `src/data_ingestion/`: external data fetchers and backfill runner.
- `src/modeling/`: Module 3 training, evaluation, persistence, and prediction code.
- `src/utils/`: config and logging helpers.
- `tests/`: unit tests for Modules 1-3.
