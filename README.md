# NYC Taxi Trip Duration

Predict NYC taxi trip duration using tabular regression models. The repository includes an in-depth Jupyter notebook comparing six models on the full dataset, shared modular code in `src/`, and a quick command-line demo script (`predict.py`).

## Model Results

The table below lists the validation scores for all six models. Models were trained on `log1p(trip_duration)` and evaluated using Root Mean Squared Logarithmic Error (RMSLE) as the primary competition metric, alongside $R^2$ on the seconds scale.

| Model | Validation RMSLE ↓ | Validation R² ↑ |
|---|---:|---:|
| Linear Regression | 0.36813 | 0.70585 |
| Ridge | 0.37313 | 0.69949 |
| Lasso | 0.39389 | 0.67072 |
| HistGradientBoosting | 0.30711 | 0.79220 |
| LightGBM | 0.29846 | 0.80094 |
| XGBoost | **0.29499** | **0.80624** |

**XGBoost** achieved the best overall performance on the instructor-provided validation split, with the lowest RMSLE (0.29499) and highest $R^2$ (0.80624).

## Project Layout

```text
.
├── NYC_Taxi_Duration_Model.ipynb                   # Full EDA, 6-model comparison, and submission generation
├── prepare_splits.py                                # Create local splits from Kaggle's labeled training data
├── predict.py                                      # Quick CLI demo estimating single-trip duration (Ridge baseline)
├── src/
│   ├── __init__.py                                 # Package module
│   └── taxi_duration_models.py                     # Data loading, cleaning, features, pipelines, evaluation
├── data/
│   └── README.md                                   # Dataset source and setup instructions
├── docs/
│   └── methodology.md                              # Data cleaning, features, and evaluation notes
└── requirements.txt                                # Python dependencies
```

Running the notebook creates `submission.csv` locally; that generated output is ignored by Git.

## Setup

Requires Python 3.10 or newer. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install required packages:
```bash
python -m pip install -r requirements.txt
```

## Data

The source is the [NYC Taxi Trip Duration Kaggle competition](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data). Kaggle access requires an account and acceptance of the competition rules. The competition data and instructor-provided splits are not included in this repository because their terms do not allow public redistribution.

The reported scores use the course-provided `train.csv`, `val.csv`, and `test.csv` splits. Ask the instructor for those exact files and place them in `data/` to reproduce the results. If you do not have the course splits, download Kaggle's labeled `train.zip` to `data/raw/train.zip` and run `python prepare_splits.py`; it creates a reproducible 70/15/15 split with seed 42. This independently generated split lets you run the notebook, but its scores will differ from the table. See [`data/README.md`](data/README.md) for details.

The notebook writes predictions for whichever `test` split is in use to `submission.csv`. That file matches the local/course holdout IDs; it is suitable for the Kaggle leaderboard only if `test.csv` is replaced with Kaggle's official unlabeled test file and its IDs are preserved.

## How to Run

### 1. Fast Command-Line Demo (`predict.py`)
For an instant demonstration estimating duration for a single ride request:

```bash
# Default demo trip (Times Square to JFK Airport):
python predict.py

# Custom trip coordinates and time:
python predict.py --pickup-lat 40.7527 --pickup-lon -73.9772 --dropoff-lat 40.7484 --dropoff-lon -73.9857 --datetime "2016-04-15 14:00:00" --passengers 2
```
*Note: `predict.py` trains a fast baseline Ridge model on a 5,000-row sample of the training data for quick CLI demonstration in ~1-2 seconds.*

### 2. Full Model Comparison Notebook
To explore the data, examine feature distributions, compare all six models, and generate `submission.csv`:

```bash
python -m jupyter lab
```

Open `NYC_Taxi_Duration_Model.ipynb` and run cells in order. The notebook selects the best model (XGBoost) and saves predictions for the current test split to `submission.csv`.
