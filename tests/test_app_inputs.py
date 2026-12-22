"""Run:  python tests/test_app_inputs.py
Checks the application with the sample CSV files (the cases of the live demo)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))

from predict import known_categories, load_models, predict, validate  # noqa: E402

regression, classification, clustering = load_models()
reg_model = regression["models"][regression["best"]]
clf_model = classification["models"][classification["best"]]
categories = known_categories(clf_model)

for file in sorted((ROOT / "samples").glob("*.csv")):
    data = pd.read_csv(file)
    valid, errors, warnings = validate(data, categories)
    print(f"\n=== {file.name}: {len(data)} rows, {len(valid)} accepted")
    for message in errors:
        print("  ERROR  ", message)
    for message in warnings:
        print("  WARNING", message)
    if len(valid):
        result = predict(valid, reg_model, clf_model, clustering)
        assert result["RainProbability"].between(0, 1).all()
        assert result["MaxTempTomorrow"].notna().all()
        print(result[["Location", "RainProbability", "RainTomorrow",
                      "MaxTempTomorrow", "Cluster"]].head().to_string(index=False))

    if file.name in ("sample_valid.csv", "sample_reordered.csv"):
        assert len(valid) == len(data)
    if file.name == "sample_invalid.csv":
        assert errors and len(valid) < len(data)
    if file.name == "sample_wrong_columns.csv":
        assert errors and len(valid) == 0

print("\nAll checks passed.")
