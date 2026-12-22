# Tomorrow's Weather Prediction System

Data Science group project – Benha University, Faculty of Computers & Artificial Intelligence.

From today's weather measurements the system predicts:

| Task | Output | Selected model |
|---|---|---|
| Regression | tomorrow's maximum temperature | Linear Regression (test RMSE 3.09 °C, R² 0.81) |
| Classification | will it rain tomorrow + probability | Logistic Regression (test accuracy 0.86, ROC-AUC 0.87) |
| Clustering | type of weather day (4 groups) | K-Means++ |

## Setup (Python 3.13)

```bash
pip install -r requirements.txt
```

## Dataset

`data/weatherAUS.csv` (289,347 rows, 24 columns). If it is not in the folder, download it from
https://rattle.togaware.com/weatherAUS.csv into `data/`.
Source: Australian Bureau of Meteorology observations (© Commonwealth of Australia), published by the `rattle` project. Used for education.

## Run

```bash
streamlit run app.py
```

The trained models are already saved in `models/`, so no training is needed.

To train again (about 10 minutes):

```bash
python src/train.py
python src/make_samples.py
python tests/test_app_inputs.py
```

## Folders

| Path | Content |
|---|---|
| `notebooks/Weather_Project.ipynb` | data audit, preprocessing, EDA, models, experiments |
| `src/prepare.py` | cleaning, feature engineering, preprocessing pipeline |
| `src/train.py` | models, tuning, experiments E01–E09, clustering |
| `src/predict.py` | input validation, prediction, database |
| `app.py` | Streamlit application |
| `models/` | saved pipelines and models |
| `results/` | result tables |
| `samples/` | CSV files for the live demo (valid, reordered, missing/unknown, invalid, wrong columns) |
| `tests/` | checks of the sample files |

## Bonus challenges

1. Automatic model selection
2. Dynamic decision threshold
3. Database integration (SQLite)
