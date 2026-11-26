# Methodology

## Data and Target

The dataset originates from the [NYC Taxi Trip Duration Kaggle competition](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data). The project uses three instructor-supplied splits: `train.csv`, `val.csv`, and `test.csv`, located in `data/` (or the project root). These large files are kept local and excluded from Git via `.gitignore`.

- **Target**: `trip_duration` in seconds.
- `train.csv` and `val.csv` require the target `trip_duration`.
- `test.csv`: The local test file contains a `trip_duration` column; however, it is treated as optional and is **never used** as a model feature, during preprocessing, or for model selection.
- Models are trained on `log1p(trip_duration)` to reduce target skewness and directly optimize the competition's RMSLE metric.

## Cleaning Rules

Training and validation records are filtered to valid NYC coordinates and realistic trip boundaries via `src.taxi_duration_models.clean_data()`:
- Pickup & dropoff latitude: between 40.55 and 40.95
- Pickup & dropoff longitude: between -74.10 and -73.65
- Trip duration: between 120 and 10,000 seconds
- Passenger count: between 1 and 6

Test records are not filtered to preserve original test IDs, counts, and row ordering.

## Features

Derived by `src.taxi_duration_models.add_features()`:
- **Temporal**: `hour`, `dayofweek`, `month`, `is_weekend`, and `pickup_period` (Late Night, Morning Rush, Midday, Evening Rush, Night).
- **Spatial distances**: `haversine_km` (great-circle distance via `calculate_haversine_distance()`), `vertical_distance`, `horizontal_distance`, `euclidean_distance`, `manhattan_distance`, `vertical_km`, and `horizontal_km`.
- **Non-linear & interaction terms**: `log_haversine_km`, `log_vertical_km`, `log_horizontal_km`, `log_haversine_km_sq`, and rush-hour distance interactions (`log_haversine_rush_interaction`).

Missing required coordinate or time columns in input DataFrames raise an informative `ValueError` before transformation.

## Model Comparison and Evaluation

The primary analysis in `NYC_Taxi_Duration_Model.ipynb` compares six models:
1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. HistGradientBoosting
5. LightGBM
6. XGBoost

The primary comparison metric is validation Root Mean Squared Logarithmic Error (RMSLE). $R^2$ is also evaluated on the original seconds scale. Model pipelines and the evaluation function are modularized in `src/taxi_duration_models.py`.

XGBoost achieved the best validation score (RMSLE 0.29499, $R^2$ 0.80624) and is selected to generate predictions for the configured local test split (`submission.csv`) via `create_submission()`. The file is a valid Kaggle leaderboard submission only when the configured test file is Kaggle's official unlabeled test set with its original IDs and row order.

## Fast CLI Demonstration (`predict.py`)

For fast single-trip estimation outside the notebook, `predict.py` trains a baseline Ridge pipeline on a 5,000-row training sample to predict duration in seconds and minutes from terminal inputs in ~1-2 seconds.
