# Data Setup

The source is Kaggle's [NYC Taxi Trip Duration competition](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data), based on 2016 New York City taxi trip records. Kaggle requires users to sign in and accept the competition rules before accessing the files. The data is subject to those rules, so this repository does not redistribute the Kaggle files or the course-provided splits.

## Files this project expects

To reproduce the exact results in the repository README, obtain the instructor's split files and place them in this folder:

```text
data/
├── train.csv   # Training split; must contain trip_duration
├── val.csv     # Validation split; must contain trip_duration
└── test.csv    # Holdout split used for predictions; trip_duration is optional
```

The loader also accepts compressed files named `train.zip`, `val.zip`, and `test.zip` containing the corresponding CSV. Keep all these local files out of Git; the project `.gitignore` excludes CSV and ZIP data files.

## Run with Kaggle's original data

If you do not have the course splits, download Kaggle's labeled `train.zip` from the data page and save it as `data/raw/train.zip`. From the repository root, run:

```bash
python prepare_splits.py
```

This creates `data/train.csv`, `data/val.csv`, and `data/test.csv` using a deterministic 70/15/15 split (seed 42). It refuses to overwrite existing split files unless you pass `--overwrite`. The generated split lets you run the notebook, but it will not reproduce the instructor's validation scores. The `test.csv` is a local holdout from Kaggle's labeled training file, so its predictions are not an official Kaggle leaderboard submission.

The dataset is subject to Kaggle's [competition rules](https://www.kaggle.com/competitions/nyc-taxi-trip-duration/rules). Do not publish or share the competition data outside the permissions in those rules. To create an official Kaggle submission, use Kaggle's separate unlabeled test file and preserve its IDs and order.
