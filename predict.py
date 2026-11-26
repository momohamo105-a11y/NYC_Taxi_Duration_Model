"""CLI tool to estimate NYC taxi trip duration for a single ride request."""

import argparse
import sys
import numpy as np

from src.taxi_duration_models import (
    CATEGORICAL_COLUMNS,
    MAX_LATITUDE,
    MAX_LONGITUDE,
    MIN_LATITUDE,
    MIN_LONGITUDE,
    NUMERIC_COLUMNS,
    add_features,
    build_linear_models,
    clean_data,
    load_dataset,
    predict_trip_duration,
)

SAMPLE_TRAIN_ROWS = 5000


def train_demo_baseline(sample_size=SAMPLE_TRAIN_ROWS):
    """Train a fast baseline Ridge model on a dataset sample for quick demonstration."""
    train_df = load_dataset("train")
    if len(train_df) > sample_size:
        train_df = train_df.iloc[:sample_size]

    cleaned = clean_data(train_df)
    feat_df = add_features(cleaned)

    x_train = feat_df[CATEGORICAL_COLUMNS + NUMERIC_COLUMNS]
    y_train_log = np.log1p(feat_df["trip_duration"].to_numpy())

    models = build_linear_models(CATEGORICAL_COLUMNS, NUMERIC_COLUMNS)
    ridge_pipeline = models["Ridge"]
    ridge_pipeline.fit(x_train, y_train_log)
    return ridge_pipeline


def check_nyc_bounds(lat, lon, label):
    """Return a warning string if coordinates are outside standard NYC taxi bounds."""
    if not (MIN_LATITUDE <= lat <= MAX_LATITUDE and MIN_LONGITUDE <= lon <= MAX_LONGITUDE):
        return (
            f"Note: {label} ({lat:.4f}, {lon:.4f}) is outside standard NYC training bounds "
            f"(lat {MIN_LATITUDE} to {MAX_LATITUDE}, lon {MIN_LONGITUDE} to {MAX_LONGITUDE})."
        )
    return None


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate NYC taxi trip duration for a single ride request.\n"
            "Uses a fast baseline Ridge model trained on a sample for instant CLI demonstration.\n"
            "(For the full model comparison and best tuned XGBoost model, see the notebook.)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  # Run the default demonstration trip (Times Square to JFK Airport):
  python predict.py

  # Short trip from Grand Central to Empire State Building:
  python predict.py --pickup-lat 40.7527 --pickup-lon -73.9772 --dropoff-lat 40.7484 --dropoff-lon -73.9857 --datetime "2016-04-15 14:00:00" --passengers 2

  # Evening rush hour trip from Financial District to Upper East Side:
  python predict.py --pickup-lat 40.7075 --pickup-lon -74.0090 --dropoff-lat 40.7736 --dropoff-lon -73.9566 --datetime "2016-06-15 17:45:00" --passengers 1
""",
    )
    parser.add_argument("--pickup-lat", type=float, default=40.7580, help="Pickup latitude (default: 40.7580)")
    parser.add_argument("--pickup-lon", type=float, default=-73.9855, help="Pickup longitude (default: -73.9855)")
    parser.add_argument("--dropoff-lat", type=float, default=40.6413, help="Dropoff latitude (default: 40.6413)")
    parser.add_argument("--dropoff-lon", type=float, default=-73.7781, help="Dropoff longitude (default: -73.7781)")
    parser.add_argument("--datetime", type=str, default="2016-06-01 18:30:00", help="Pickup datetime (YYYY-MM-DD HH:MM:SS)")
    parser.add_argument("--passengers", type=int, default=1, help="Passenger count (1-6)")
    parser.add_argument("--vendor", type=int, default=1, choices=[1, 2], help="Taxi vendor ID (1 or 2)")
    parser.add_argument("--flag", type=str, default="N", choices=["Y", "N", "y", "n"], help="Store and forward flag (Y/N)")

    args = parser.parse_args()

    # Check for geographic warnings (outside typical NYC bounds)
    warnings = []
    w_pickup = check_nyc_bounds(args.pickup_lat, args.pickup_lon, "Pickup location")
    if w_pickup:
        warnings.append(w_pickup)
    w_dropoff = check_nyc_bounds(args.dropoff_lat, args.dropoff_lon, "Dropoff location")
    if w_dropoff:
        warnings.append(w_dropoff)

    print(f"Fitting demo baseline model (Ridge on {SAMPLE_TRAIN_ROWS:,} training rows)...")
    try:
        model = train_demo_baseline(sample_size=SAMPLE_TRAIN_ROWS)
    except FileNotFoundError as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)

    result = predict_trip_duration(
        model=model,
        pickup_latitude=args.pickup_lat,
        pickup_longitude=args.pickup_lon,
        dropoff_latitude=args.dropoff_lat,
        dropoff_longitude=args.dropoff_lon,
        pickup_datetime=args.datetime,
        passenger_count=args.passengers,
        vendor_id=args.vendor,
        store_and_fwd_flag=args.flag.upper(),
    )

    print("\n==================================================")
    print("         NYC Taxi Trip Duration Estimation        ")
    print("==================================================")
    print(f"Demo Model          : Ridge Regression (fast baseline on {SAMPLE_TRAIN_ROWS:,} rows)")
    print("                      (Best tuned model in notebook comparison: XGBoost)")
    print("--------------------------------------------------")
    print(f"Pickup coordinates  : ({args.pickup_lat:.4f}, {args.pickup_lon:.4f})")
    print(f"Dropoff coordinates : ({args.dropoff_lat:.4f}, {args.dropoff_lon:.4f})")
    print(f"Pickup time         : {args.datetime} ({result['pickup_period']})")
    print(f"Passengers          : {args.passengers}")
    print(f"Vendor ID           : {args.vendor}")
    print(f"Store & Fwd Flag    : {args.flag.upper()}")
    print(f"Weekend trip        : {'Yes' if result['is_weekend'] else 'No'}")
    print("--------------------------------------------------")
    print(f"Estimated distance  : {result['distance_km']} km (Haversine)")
    print(f"Estimated duration  : {result['duration_seconds']:,} seconds (~{result['duration_minutes']} minutes)")
    if warnings:
        print("--------------------------------------------------")
        for warn in warnings:
            print(f"(!) {warn}")
    print("==================================================\n")


if __name__ == "__main__":
    main()
