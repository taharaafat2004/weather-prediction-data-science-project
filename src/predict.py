"""Input validation, prediction and saving predictions to the database."""
import sqlite3
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from prepare import (FEATURES, INPUT_COLUMNS, NUMERIC_COLUMNS, ROOT, TEXT_COLUMNS,
                     VALID_RANGES, add_features)

DB_PATH = ROOT / "predictions.db"


def load_models():
    """Load the saved models (no retraining when the app starts)."""
    return (joblib.load(ROOT / "models" / "regression.joblib"),
            joblib.load(ROOT / "models" / "classification.joblib"),
            joblib.load(ROOT / "models" / "clustering.joblib"))


def known_categories(model):
    """Categories that the OneHotEncoder saw during training."""
    encoder = model["prep"].named_transformers_["cat"]["onehot"]
    return {col: list(values) for col, values in zip(TEXT_COLUMNS, encoder.categories_)}


def validate(df, categories):
    """Return (valid rows, error messages, warning messages).

    Rows with invalid values are rejected. Missing values and unknown categories
    are accepted with a warning because the pipeline can handle them.
    """
    errors, warnings = [], []
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        return df.iloc[0:0], ["Missing columns: " + ", ".join(missing)], warnings
    if len(df) == 0:
        return df, ["The file has no rows."], warnings

    df = df[INPUT_COLUMNS].reset_index(drop=True)   # fixes reordered / extra columns
    bad_rows = pd.Series(False, index=df.index)

    def row_numbers(mask):
        numbers = [str(i + 1) for i in df.index[mask][:10]]
        return ", ".join(numbers) + (" ..." if mask.sum() > 10 else "")

    for col in NUMERIC_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        not_number = values.isna() & df[col].notna()
        if not_number.any():
            errors.append(f"{col}: not a number in row(s) {row_numbers(not_number)}")
        low, high = VALID_RANGES[col]
        outside = values.notna() & ~values.between(low, high)
        if outside.any():
            errors.append(f"{col}: must be between {low} and {high} (row(s) {row_numbers(outside)})")
        bad_rows |= not_number | outside
        df[col] = values.astype(float)

    wrong_temp = df["MinTemp"] > df["MaxTemp"]
    if wrong_temp.any():
        errors.append(f"MinTemp is greater than MaxTemp (row(s) {row_numbers(wrong_temp)})")
        bad_rows |= wrong_temp

    empty = df[NUMERIC_COLUMNS].isna().all(axis=1) & ~bad_rows
    if empty.any():
        errors.append(f"No weather measurements at all (row(s) {row_numbers(empty)})")
        bad_rows |= empty

    for col in TEXT_COLUMNS:
        df[col] = df[col].apply(lambda v: str(v).strip() if pd.notna(v) and str(v).strip() else np.nan)
        unknown = df[col].notna() & ~df[col].isin(categories[col])
        if unknown.any():
            names = ", ".join(sorted(set(df.loc[unknown, col]))[:5])
            warnings.append(f"{col}: unknown value(s) {names}. They are ignored by the model.")

    bad_date = pd.to_datetime(df["Date"], errors="coerce", format="mixed").isna()
    if bad_date.any():
        warnings.append(f"Date is missing or invalid in row(s) {row_numbers(bad_date)}")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed")

    missing_values = int(df[NUMERIC_COLUMNS + TEXT_COLUMNS].isna().sum().sum())
    if missing_values:
        warnings.append(f"{missing_values} missing value(s) were filled by the saved pipeline.")

    return df[~bad_rows], errors, warnings


def predict(df, reg_model, clf_model, clustering, threshold=0.5):
    """df must already be validated."""
    data = add_features(df)
    result = df.copy()
    probability = clf_model.predict_proba(data[FEATURES])[:, 1]
    result["RainProbability"] = probability.round(3)
    result["RainTomorrow"] = np.where(probability >= threshold, "Yes", "No")
    result["MaxTempTomorrow"] = reg_model.predict(data[FEATURES]).round(1)
    cluster_data = clustering["prep"].transform(data[clustering["features"]])
    result["Cluster"] = clustering["kmeans"].predict(cluster_data)
    return result


def save_predictions(result, source):
    """Database integration: keep every prediction in SQLite."""
    columns = ["Date", "Location", "RainProbability", "RainTomorrow", "MaxTempTomorrow", "Cluster"]
    record = result[columns].copy()
    record["Date"] = record["Date"].astype(str)
    record.insert(0, "Source", source)
    record.insert(0, "CreatedAt", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    connection = sqlite3.connect(DB_PATH)
    record.to_sql("predictions", connection, if_exists="append", index=False)
    connection.close()


def read_history():
    if not DB_PATH.exists():
        return pd.DataFrame()
    connection = sqlite3.connect(DB_PATH)
    history = pd.read_sql("SELECT * FROM predictions ORDER BY CreatedAt DESC LIMIT 500", connection)
    connection.close()
    return history
