"""Build the PDF technical report.

1. Write the team data in docs/team.csv (UTF-8, no commas inside a cell).
2. Run:  python docs/make_report.py
"""
from pathlib import Path

import pandas as pd
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SHOTS = RESULTS / "screenshots"

pdf = FPDF()
pdf.set_auto_page_break(True, margin=15)
# Arial + text shaping so that Arabic student names are written correctly
pdf.add_font("Arial", "", "C:/Windows/Fonts/arial.ttf")
pdf.add_font("Arial", "B", "C:/Windows/Fonts/arialbd.ttf")
pdf.set_text_shaping(True)


def title(text):
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(20, 60, 110)
    pdf.ln(3)
    pdf.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)


def text(content):
    pdf.set_font("Helvetica", "", 10.5)
    pdf.multi_cell(0, 5.5, content, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def bullets(items):
    for item in items:
        text("- " + item)


def table(data, widths=None, size=8.5, font="Helvetica"):
    pdf.set_font(font, "", size)
    with pdf.table(col_widths=widths, text_align="LEFT", line_height=5) as grid:
        for row in [list(data.columns)] + data.astype(str).values.tolist():
            line = grid.row()
            for value in row:
                line.cell(value)
    pdf.ln(3)


def figure(path, caption, width=170):
    from PIL import Image
    with Image.open(path) as image:
        height = width * image.height / image.width
    if pdf.get_y() + height + 8 > pdf.h - 15:
        pdf.add_page()
    pdf.image(str(path), x=(pdf.w - width) / 2, w=width)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, caption, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def fig(number, caption, width=160):
    figure(FIGURES / f"fig{number:02d}.png", caption, width)


def results(name, columns, rename=None):
    data = pd.read_csv(RESULTS / name)[columns]
    return data.round(3).rename(columns=rename or {})


# ------------------------------ cover page ---------------------------------
team = pd.read_csv(ROOT / "docs" / "team.csv", dtype=str).fillna("")
pdf.add_page()
pdf.set_font("Helvetica", "B", 16)
for line in ["Benha University", "Faculty of Computers & Artificial Intelligence",
             "Fourth Year - Scientific Computing Department", "Course: Data Science"]:
    pdf.cell(0, 9, line, align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(12)
pdf.set_font("Helvetica", "B", 22)
pdf.multi_cell(0, 11, "Tomorrow's Weather Prediction System", align="C",
               new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 12)
pdf.cell(0, 8, "End-to-end machine learning system: regression, classification and clustering",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(15)
cover = team[["Student Name", "Section", "Student Code"]].copy()
cover["Grade"] = ""
table(cover, widths=(85, 22, 40, 23), size=11, font="Arial")

# ------------------------------ content ------------------------------------
pdf.add_page()
title("1. Problem, objectives and users")
text("At the end of a day the system predicts tomorrow's maximum temperature (regression), whether it "
     "will rain tomorrow (classification) and groups the current day into a weather type (clustering). "
     "Intended users: farmers, event organizers, delivery companies and anyone planning outdoor work. "
     "Value: irrigation, scheduling and safety decisions can be taken one day earlier.")
title("2. Data")
text("Source: daily observations of 49 Australian weather stations (Bureau of Meteorology, Commonwealth "
     "of Australia), published by the rattle project as weatherAUS.csv: "
     "https://rattle.togaware.com/weatherAUS.csv . Free public download, used for education with "
     "attribution. Size before cleaning: 289,347 rows and 24 columns (2007-2026), numerical and "
     "categorical, with real missing values and class imbalance (about 22% rainy days).")
text("Inputs: location, date, temperatures (min, max, 9 am, 3 pm), rainfall, wind direction and speed, "
     "humidity, pressure, cloud cover and RainToday. All are known at the end of today.")
text("Targets: MaxTempTomorrow (maximum temperature of the next calendar day at the same station) and "
     "RainTomorrow (more than 1 mm of rain). RISK_MM is tomorrow's rainfall, so it is removed to "
     "prevent target leakage.")
text("Limitations: only Australia; many stations do not measure cloud, sunshine or evaporation; station "
     "coverage differs between years (2016 has January only).")

title("3. Preprocessing")
bullets([
    "Audit: no duplicated (Date, Location) rows, no inconsistent spellings, no impossible values.",
    "9,934 rows without a target were removed. RISK_MM, Evaporation and Sunshine were dropped "
    "(leakage, or about 60% missing). Result: 279,413 clean rows.",
    "40,000 rows are sampled (seed 42) to keep training fast. Oldest 80% = training (31,998), "
    "newest 20% = test (8,002), split date 2023-07-26.",
    "Missing values: median (numbers) and most frequent (text), learned from training data only.",
    "Encoding: One-hot, unknown categories are ignored. Scaling: standardization.",
    "New features: TempRange, TempChange, HumidityChange, PressureChange, Month.",
    "Everything is inside Pipeline + ColumnTransformer, saved with the model and reused in the app.",
])
fig(1, "Missing values before cleaning")
fig(2, "Before and after cleaning", 150)
text("Outliers: IQR marks about 20% of rainfall values because most days have 0 mm. These are real rainy "
     "days, so they are kept (experiment E02 shows capping changes almost nothing).")
fig(3, "Rainfall before and after IQR capping", 150)
fig(5, "Feature selection scores for rain", 130)
fig(6, "PCA explained variance", 120)

title("4. Exploratory data analysis")
questions = [
    (7, "Q1 (line). How does temperature change in the year? Hottest in January, coldest in July."),
    (8, "Q2 (area). When is rain more likely? In winter (June-August), about 25-26%."),
    (9, "Q3 (histogram). Distribution of the target? Close to normal around 23 C."),
    (10, "Q4 (pie). Are classes balanced? No, 22% rainy days only."),
    (11, "Q5 (bar). Wettest and driest places? Coast above 30%, desert about 7%."),
    (12, "Q6 (box). Humidity before rainy days? Median 71% against 48%."),
    (13, "Q7 (scatter). Today's and tomorrow's temperature? Correlation 0.87."),
    (14, "Q8 (bubble). Humidity and rain by location: humid places get more and heavier rain."),
    (15, "Q9 (bar). Rain today then rain tomorrow? 47% against 15%."),
    (16, "Q10 (line). Pressure and rain? 62% below 1000 hPa, 11% above 1030 hPa."),
    (17, "Q11 (heatmap). Correlations: rain follows Humidity3pm and Cloud3pm."),
    (18, "Q12 (line). Anything strange? 2016 looks hot because only January was recorded."),
]
for number, caption in questions:
    fig(number, caption, 125)
text("Main insights:")
bullets(["High 3 pm humidity and low pressure warn of rain.",
         "After a rainy day, rain is about three times more likely.",
         "Today's maximum temperature is a strong first guess for tomorrow's.",
         "Rain risk depends strongly on the location, so planning must be local.",
         "Rain days are the minority, so the alert threshold should follow the cost of a missed rain."])

title("5. Methods and results")
text("Model selection uses 5-fold TimeSeriesSplit cross validation on the training data and "
     "GridSearchCV. The test set is used only for the final report. The best model is selected "
     "automatically by validation RMSE (regression) and ROC-AUC (classification).")
text("Regression (test set):")
table(results("regression_results.csv", ["Model", "MAE", "MSE", "RMSE", "R2", "Train_seconds",
                                         "Predict_seconds", "Size_KB"]))
text("Classification (test set, positive class = rain, binary metrics):")
table(results("classification_results.csv",
              ["Model", "Accuracy", "Precision", "Recall", "F1", "Specificity", "ROC_AUC",
               "Train_seconds", "Size_KB"]))
text("Linear Regression minimizes the sum of squared errors. Residuals are centred on zero; the "
     "largest errors are sudden weather changes.")
fig(19, "Linear Regression: predicted vs actual, residuals and error distribution", 180)
text("Logistic Regression gives a probability. At threshold 0.5 precision is 0.72 and recall 0.52; a "
     "lower threshold catches more rain with more false alarms.")
fig(20, "Probabilities, confusion matrix and ROC curve", 180)
fig(21, "Classification tree (first levels)", 180)
fig(22, "Regression tree (first levels)", 180)
text("A tree without limits reaches training AUC 1.00 but about 0.70 on validation (overfitting). Depth "
     "about 6 or cost-complexity pruning fixes it.")
fig(23, "Tree depth and overfitting", 120)
fig(24, "AdaBoost: number of estimators and learning rate", 170)

title("6. Clustering")
text("Standardized weather measurements of today, without any target. K = 4 is chosen from the elbow "
     "curve and the silhouette score. Silhouette is low for every K because weather changes gradually.")
fig(25, "Elbow and silhouette", 160)
fig(26, "Random initialization vs K-Means++ (20 runs)", 100)
fig(27, "Dendrogram (ward linkage)", 170)
table(results("clustering_compare.csv", ["Method", "Silhouette", "Davies_Bouldin",
                                         "Calinski_Harabasz", "Sizes"]))
fig(28, "Clusters in 2D (PCA)", 120)
text("Cluster 0: mild, humid and cloudy (rain tomorrow about 42%). Cluster 1: hot and dry (9%). "
     "Cluster 2: cool, dry, high pressure (10%). Cluster 3: heavy rain days (70%).")

title("7. Experiments E01-E09 (validation scores)")
table(results("experiments.csv", ["Experiment", "Option", "Regression_RMSE", "Classification_AUC"]),
      widths=(40, 60, 35, 40))
text("E06 default vs tuned (regression: RMSE, classification: ROC-AUC):")
table(results("tuning.csv", ["Task", "Model", "Default_CV", "Tuned_CV"]))
text("Class imbalance:")
table(results("imbalance.csv", ["Option", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]))
bullets([
    "E01: median and mean are almost equal. Dropping rows is scored on easier rows and cannot be "
    "used in the application.",
    "E02/E03: outlier capping changes little; standardization is best for Logistic Regression.",
    "E04/E05: engineered features help a little; feature selection to 30 and PCA lose accuracy.",
    "E06: tuning matters most for the decision tree.",
    "E07: AdaBoost is better than one tree for rain and almost equal for temperature.",
    "E08: similar inertia, but K-Means++ needs fewer iterations (about 36 vs 47).",
    "E09: K-Means++ is better than ward hierarchical; average linkage puts almost all days in one "
    "cluster.",
])

title("8. Application")
text("Streamlit application: overview, data exploration, manual prediction, batch CSV prediction with "
     "export, clusters, model comparison, decision threshold and prediction history. Saved pipelines "
     "are loaded at start (no retraining). Inputs are validated: missing columns, text in numeric "
     "fields, impossible values and MinTemp above MaxTemp give clear errors; missing values and unknown "
     "categories give a warning; column order does not matter.")
for name, caption in [("1_overview", "Overview"), ("2_exploration", "Data exploration"),
                      ("3_single_prediction", "Manual prediction"), ("4_batch_errors", "Batch upload with errors"),
                      ("5_clusters", "Clusters"), ("6_model_comparison", "Model comparison"),
                      ("7_threshold", "Decision threshold"), ("8_history", "Prediction history")]:
    figure(SHOTS / f"{name}.jpg", caption, 140)

title("9. Bonus challenges")
bullets([
    "Automatic model selection. Purpose: choose the deployed model without using the test set. "
    "Implementation: src/train.py marks the best validation score. Limitation: only three candidates "
    "per task.",
    "Dynamic decision threshold. Purpose: adapt rain alerts to the user's cost. Implementation: app "
    "page with precision, recall, F1 and confusion matrix on the test data. Limitation: the threshold "
    "should be chosen on validation data, the page is for demonstration.",
    "Database integration. Purpose: keep a history of predictions. Implementation: SQLite table "
    "'predictions'. Limitation: local file, no user accounts, true outcomes are not stored.",
])
title("10. Limitations")
bullets(["Only Australian stations; a new location is treated as unknown.",
         "One day of history only; far weather systems are not seen.",
         "About half of rainy days are missed at threshold 0.5.",
         "Trained on a sample of 40,000 rows; no automatic retraining."])
title("11. Source code and team roles")
text("src/prepare.py (cleaning, features, pipeline), src/train.py (models, experiments, clustering), "
     "src/predict.py (validation, prediction, database), app.py (interface), "
     "notebooks/Weather_Project.ipynb (analysis), tests/test_app_inputs.py, samples/.")
table(team[["Student Name", "Part"]], widths=(70, 110), size=10, font="Arial")

pdf.output(str(ROOT / "docs" / "Technical_Report.pdf"))
print("docs/Technical_Report.pdf written,", pdf.pages_count, "pages")
