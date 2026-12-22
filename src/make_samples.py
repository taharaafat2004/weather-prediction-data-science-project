"""Create the sample CSV files from the test period.   Run:  python src/make_samples.py"""
import numpy as np
import pandas as pd

from prepare import INPUT_COLUMNS, ROOT

samples = ROOT / "samples"
samples.mkdir(exist_ok=True)

test = pd.read_csv(ROOT / "results" / "test_data.csv")
data = test[INPUT_COLUMNS].sample(10, random_state=1).reset_index(drop=True)
data.to_csv(samples / "sample_valid.csv", index=False)

# columns in a different order
data[list(reversed(INPUT_COLUMNS))].to_csv(samples / "sample_reordered.csv", index=False)

# missing values and unknown categories
messy = data.copy()
messy.loc[0, ["Humidity3pm", "Pressure3pm"]] = np.nan
messy.loc[1, "WindGustDir"] = np.nan
messy.loc[2, "Location"] = "Benha"
messy.loc[3, "WindDir3pm"] = "XYZ"
messy.to_csv(samples / "sample_missing_unknown.csv", index=False)

# invalid and extreme values
bad = data.astype({"Humidity9am": object})
bad.loc[0, "Humidity9am"] = "high"
bad.loc[1, "Humidity3pm"] = 150
bad.loc[2, "Rainfall"] = -5
bad.loc[3, "MinTemp"] = 45
bad.loc[3, "MaxTemp"] = 20
bad.loc[4, "Rainfall"] = 900       # extreme but possible -> accepted
bad.to_csv(samples / "sample_invalid.csv", index=False)

data.drop(columns=["Humidity3pm", "Location"]).to_csv(samples / "sample_wrong_columns.csv", index=False)
print("Sample files written to", samples)
