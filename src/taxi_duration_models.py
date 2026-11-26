"""Reusable model definitions, feature engineering, and evaluation for NYC taxi duration."""

import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)

RANDOM_SEED = 42

# Geographic boundary limits for NYC taxi filtering
MIN_LATITUDE = 40.55
MAX_LATITUDE = 40.95
MIN_LONGITUDE = -74.10
MAX_LONGITUDE = -73.65

# Outlier filter bounds for training trips
MIN_TRIP_DURATION = 120
MAX_TRIP_DURATION = 10_000
MIN_PASSENGERS = 1
MAX_PASSENGERS = 6

# Feature columns
CATEGORICAL_COLUMNS = [
    "vendor_id",
    "store_and_fwd_flag",
    "pickup_period",
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "passenger_count",
]

NUMERIC_COLUMNS = [
    "log_haversine_km",
    "log_vertical_km",
    "log_horizontal_km",
    "log_haversine_km_sq",
    "log_haversine_rush_interaction",
    "euclidean_distance",
    "vertical_distance",
    "horizontal_distance",
    "manhattan_distance",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
]

FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS


def find_data_dir(search_dirs=("data", ".")):
    """Find the directory containing the dataset files."""
    for directory in search_dirs:
        if os.path.exists(directory):
            if any(os.path.exists(os.path.join(directory, f)) for f in ["train.zip", "train.csv"]):
                return directory
    return "data"


def load_dataset(filename, data_dir=None):
    """Load train, val, or test data from .zip or .csv seamlessly."""
    if data_dir is None:
        data_dir = find_data_dir()
    base_name = filename.replace(".csv", "").replace(".zip", "")
    zip_path = os.path.join(data_dir, f"{base_name}.zip")
    csv_path = os.path.join(data_dir, f"{base_name}.csv")

    if os.path.exists(zip_path):
        return pd.read_csv(zip_path)
    elif os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"Could not find {base_name}.zip or {base_name}.csv in '{data_dir}'.")


def clean_data(df, is_test=False):
    """Filter records within valid NYC geographic and trip duration bounds."""
    if is_test:
        return df.copy()

    mask = (
        df["pickup_latitude"].between(MIN_LATITUDE, MAX_LATITUDE)
        & df["dropoff_latitude"].between(MIN_LATITUDE, MAX_LATITUDE)
        & df["pickup_longitude"].between(MIN_LONGITUDE, MAX_LONGITUDE)
        & df["dropoff_longitude"].between(MIN_LONGITUDE, MAX_LONGITUDE)
    )
    if "trip_duration" in df.columns:
        mask = mask & df["trip_duration"].between(MIN_TRIP_DURATION, MAX_TRIP_DURATION)
    if "passenger_count" in df.columns:
        mask = mask & df["passenger_count"].between(MIN_PASSENGERS, MAX_PASSENGERS)

    return df[mask].copy()


def calculate_haversine_distance(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon):
    """Calculate great-circle distance between coordinates in kilometers."""
    rad_lat1 = np.radians(pickup_lat)
    rad_lon1 = np.radians(pickup_lon)
    rad_lat2 = np.radians(dropoff_lat)
    rad_lon2 = np.radians(dropoff_lon)

    delta_lat = rad_lat2 - rad_lat1
    delta_lon = rad_lon2 - rad_lon1
    haversine_term = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(rad_lat1) * np.cos(rad_lat2) * np.sin(delta_lon / 2.0) ** 2
    )
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(haversine_term, 0.0, 1.0)))


def add_features(df):
    """Derive temporal, spatial, and interaction features for taxi trips."""
    data = df.copy()
    pickup_time = pd.to_datetime(data["pickup_datetime"])

    # Temporal features
    data["hour"] = pickup_time.dt.hour
    data["dayofweek"] = pickup_time.dt.dayofweek
    data["month"] = pickup_time.dt.month
    data["is_weekend"] = data["dayofweek"].isin([5, 6]).astype(int)
    data["pickup_period"] = pd.cut(
        data["hour"],
        bins=[0, 6, 11, 16, 20, 24],
        right=False,
        labels=["Late Night", "Morning Rush", "Midday", "Evening Rush", "Night"],
    )

    # Spatial distance features
    rad_lat1 = np.radians(data["pickup_latitude"])
    data["vertical_distance"] = (data["dropoff_latitude"] - data["pickup_latitude"]).abs()
    data["horizontal_distance"] = (data["dropoff_longitude"] - data["pickup_longitude"]).abs()
    data["euclidean_distance"] = np.hypot(data["vertical_distance"], data["horizontal_distance"])
    data["manhattan_distance"] = data["vertical_distance"] + data["horizontal_distance"]

    data["haversine_km"] = calculate_haversine_distance(
        data["pickup_latitude"].to_numpy(),
        data["pickup_longitude"].to_numpy(),
        data["dropoff_latitude"].to_numpy(),
        data["dropoff_longitude"].to_numpy(),
    )
    data["vertical_km"] = data["vertical_distance"] * 111.0
    data["horizontal_km"] = data["horizontal_distance"] * (111.0 * np.cos(rad_lat1))

    # Log distance and rush-hour interaction terms
    for col in ["haversine_km", "vertical_km", "horizontal_km"]:
        data[f"log_{col}"] = np.log1p(data[col].clip(lower=0))

    data["log_haversine_km_sq"] = data["log_haversine_km"] ** 2
    rush_mask = data["pickup_period"].isin(["Morning Rush", "Evening Rush"]).astype(int)
    data["log_haversine_rush_interaction"] = data["log_haversine_km"] * rush_mask

    return data


def make_preprocessor(
    categorical_columns=CATEGORICAL_COLUMNS,
    numeric_columns=NUMERIC_COLUMNS,
    use_polynomial=False,
    scale_numeric=False,
):
    """Build the shared one-hot and numeric preprocessing pipeline."""
    numeric_steps = [
        ("to_float32", FunctionTransformer(lambda x: np.asarray(x, dtype=np.float32), validate=False))
    ]
    if use_polynomial:
        numeric_steps.append(("polynomial", PolynomialFeatures(degree=2, include_bias=False)))
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    return ColumnTransformer(
        [
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                categorical_columns,
            ),
            ("number", Pipeline(numeric_steps), numeric_columns),
        ]
    )


def build_linear_models(categorical_columns=CATEGORICAL_COLUMNS, numeric_columns=NUMERIC_COLUMNS):
    """Create Linear Regression, Ridge, and Lasso pipelines."""
    return {
        "Linear Regression": Pipeline(
            [
                ("preprocess", make_preprocessor(categorical_columns, numeric_columns, use_polynomial=True, scale_numeric=True)),
                ("model", LinearRegression(fit_intercept=True)),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("preprocess", make_preprocessor(categorical_columns, numeric_columns, use_polynomial=True, scale_numeric=True)),
                ("model", Ridge(alpha=1.0, solver="auto", random_state=RANDOM_SEED)),
            ]
        ),
        "Lasso": Pipeline(
            [
                ("preprocess", make_preprocessor(categorical_columns, numeric_columns, scale_numeric=True)),
                ("model", Lasso(alpha=0.0005, max_iter=3000, tol=1e-3, random_state=RANDOM_SEED)),
            ]
        ),
    }


def build_tree_models(categorical_columns=CATEGORICAL_COLUMNS, numeric_columns=NUMERIC_COLUMNS):
    """Create HistGradientBoosting, LightGBM, and XGBoost pipelines."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    def preprocessor():
        return make_preprocessor(categorical_columns, numeric_columns)

    return {
        "HistGradientBoosting": Pipeline(
            [
                ("preprocess", preprocessor()),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=450,
                        learning_rate=0.08,
                        max_leaf_nodes=63,
                        min_samples_leaf=40,
                        l2_regularization=1.0,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "LightGBM": Pipeline(
            [
                ("preprocess", preprocessor()),
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=1200,
                        learning_rate=0.04,
                        num_leaves=127,
                        min_child_samples=50,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        reg_lambda=3.0,
                        reg_alpha=0.1,
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                        verbosity=-1,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("preprocess", preprocessor()),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=1000,
                        max_depth=10,
                        learning_rate=0.04,
                        min_child_weight=15,
                        subsample=0.85,
                        colsample_bytree=0.8,
                        reg_lambda=3.0,
                        reg_alpha=0.2,
                        tree_method="hist",
                        n_jobs=-1,
                        objective="reg:squarederror",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }


def fit_models(models, x_train, y_train_log):
    """Fit each named model and return the fitted mapping."""
    for name, model in models.items():
        print(f"Training {name}")
        model.fit(x_train, y_train_log)
    return models


def evaluate_model(y_true, prediction_log, name, min_seconds=1.0, max_seconds=None):
    """Return RMSLE and duration-scale R² for a log-duration prediction."""
    y_true_arr = np.asarray(y_true, dtype=float).ravel()
    max_sec = max_seconds if max_seconds is not None else float(np.max(y_true_arr))
    prediction = np.clip(np.expm1(prediction_log), min_seconds, max_sec)

    return {
        "Model": name,
        "RMSLE": float(np.sqrt(mean_squared_error(np.log1p(y_true_arr), np.log1p(prediction)))),
        "R²": float(r2_score(y_true_arr, prediction)),
    }


def predict_trip_duration(
    model,
    pickup_latitude,
    pickup_longitude,
    dropoff_latitude,
    dropoff_longitude,
    pickup_datetime,
    passenger_count=1,
    vendor_id=1,
    store_and_fwd_flag="N",
):
    """Estimate the trip duration for a single taxi ride request."""
    single_trip = pd.DataFrame(
        [
            {
                "pickup_latitude": float(pickup_latitude),
                "pickup_longitude": float(pickup_longitude),
                "dropoff_latitude": float(dropoff_latitude),
                "dropoff_longitude": float(dropoff_longitude),
                "pickup_datetime": pd.to_datetime(pickup_datetime),
                "passenger_count": int(passenger_count),
                "vendor_id": int(vendor_id),
                "store_and_fwd_flag": str(store_and_fwd_flag).upper(),
            }
        ]
    )

    feat_df = add_features(single_trip)
    pred_log = model.predict(feat_df[FEATURE_COLUMNS])[0]
    pred_sec = max(1.0, float(np.expm1(pred_log)))

    return {
        "duration_seconds": round(pred_sec, 1),
        "duration_minutes": round(pred_sec / 60.0, 1),
        "distance_km": round(float(feat_df["haversine_km"].iloc[0]), 2),
        "pickup_period": str(feat_df["pickup_period"].iloc[0]),
        "is_weekend": int(feat_df["is_weekend"].iloc[0]),
    }


def create_submission(test_df, predictions, output_path="submission.csv"):
    """Create a Kaggle submission DataFrame aligned with test IDs and row order."""
    submission = pd.DataFrame(
        {
            "id": test_df["id"].values,
            "trip_duration": np.round(predictions, 2),
        }
    )

    if output_path:
        submission.to_csv(output_path, index=False)

    return submission
