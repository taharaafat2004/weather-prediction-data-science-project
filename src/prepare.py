"""Loading, cleaning, feature engineering and the preprocessing pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "weatherAUS.csv"

# Number of rows used for modeling (to keep training fast on a laptop)
SAMPLE_SIZE = 40000
RANDOM_STATE = 42

# Columns the user gives to the system (known at the end of "today")
NUMERIC_COLUMNS = ["MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm",
                   "Humidity9am", "Humidity3pm", "Pressure9am", "Pressure3pm", "Cloud9am", "Cloud3pm",
                   "Temp9am", "Temp3pm"]
TEXT_COLUMNS = ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday"]
INPUT_COLUMNS = ["Date"] + TEXT_COLUMNS + NUMERIC_COLUMNS

# New features created from the inputs
NEW_FEATURES = ["TempRange", "TempChange", "HumidityChange", "PressureChange"]

NUMERIC_FEATURES = NUMERIC_COLUMNS + NEW_FEATURES
CATEGORICAL_FEATURES = TEXT_COLUMNS + ["Month"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Targets
REG_TARGET = "MaxTempTomorrow"
CLF_TARGET = "RainTomorrow"

# Physically possible values (anything outside is an invalid record)
VALID_RANGES = {
    "MinTemp": (-30, 55), "MaxTemp": (-30, 55), "Temp9am": (-30, 55), "Temp3pm": (-30, 55),
    "Rainfall": (0, 1000),
    "WindGustSpeed": (0, 250), "WindSpeed9am": (0, 200), "WindSpeed3pm": (0, 200),
    "Humidity9am": (0, 100), "Humidity3pm": (0, 100),
    "Pressure9am": (950, 1060), "Pressure3pm": (950, 1060),
    "Cloud9am": (0, 9), "Cloud3pm": (0, 9),
}


def load_raw():
    return pd.read_csv(DATA_PATH)


def add_target(df):
    """MaxTempTomorrow = MaxTemp of the next calendar day in the same location."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Location", "Date"])
    next_max = df.groupby("Location")["MaxTemp"].shift(-1)
    next_date = df.groupby("Location")["Date"].shift(-1)
    # if there is a gap in the dates, the next row is not "tomorrow"
    df[REG_TARGET] = next_max.where((next_date - df["Date"]).dt.days == 1)
    return df


def clean(df):
    """Remove duplicates, turn invalid values into missing, drop rows without a target."""
    report = {"raw rows": len(df), "raw columns": df.shape[1]}

    df = df.drop_duplicates(subset=["Date", "Location"])
    report["duplicates removed"] = report["raw rows"] - len(df)

    invalid = 0
    df = df.copy()
    for col, (low, high) in VALID_RANGES.items():
        bad = df[col].notna() & ~df[col].between(low, high)
        invalid += int(bad.sum())
        df.loc[bad, col] = np.nan
    report["invalid values set to missing"] = invalid

    df = add_target(df)
    before = len(df)
    df = df.dropna(subset=[REG_TARGET, CLF_TARGET])
    report["rows without target removed"] = before - len(df)

    # RISK_MM is tomorrow's rainfall -> it leaks the answer of RainTomorrow
    # Evaporation and Sunshine are missing in a very large part of the data
    drop = [c for c in ["RISK_MM", "Evaporation", "Sunshine"] if c in df.columns]
    df = df.drop(columns=drop)
    report["columns dropped"] = ", ".join(drop)
    report["clean rows"] = len(df)
    return df, report


def add_features(df):
    """Feature engineering. Used in training AND in the application."""
    df = df.copy()
    df["Month"] = pd.to_datetime(df["Date"], errors="coerce").dt.month
    df["TempRange"] = df["MaxTemp"] - df["MinTemp"]
    df["TempChange"] = df["Temp3pm"] - df["Temp9am"]
    df["HumidityChange"] = df["Humidity3pm"] - df["Humidity9am"]
    df["PressureChange"] = df["Pressure3pm"] - df["Pressure9am"]
    # sklearn imputers need np.nan (not None / pd.NA) in the text columns
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def get_data():
    """Clean data, sample it, and split by time: oldest 80% train, newest 20% test."""
    df, report = clean(load_raw())
    if len(df) > SAMPLE_SIZE:
        df = df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)
    df = add_features(df).sort_values("Date").reset_index(drop=True)
    report["rows used for modeling"] = len(df)

    split_date = df["Date"].iloc[int(len(df) * 0.8)]
    train = df[df["Date"] < split_date]
    test = df[df["Date"] >= split_date]
    report["train rows"] = len(train)
    report["test rows"] = len(test)
    report["split date"] = str(split_date.date())
    return train, test, report


def make_preprocessor(numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES,
                      imputer="median", scaler=StandardScaler()):
    """ColumnTransformer: fitted on training data only, then reused everywhere."""
    num_steps = [("imputer", SimpleImputer(strategy=imputer))]
    if scaler is not None:
        num_steps.append(("scaler", scaler))

    cat_steps = [("imputer", SimpleImputer(strategy="most_frequent")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]

    return ColumnTransformer([("num", Pipeline(num_steps), numeric),
                              ("cat", Pipeline(cat_steps), categorical)])
