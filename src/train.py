"""Train all models, run experiments E01-E09 and save everything.

Run:  python src/train.py
"""
import json
import time

import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, calinski_harabasz_score, davies_bouldin_score,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score,
                             silhouette_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from prepare import (CATEGORICAL_FEATURES, CLF_TARGET, FEATURES, NEW_FEATURES, NUMERIC_COLUMNS,
                     NUMERIC_FEATURES, RANDOM_STATE, REG_TARGET, ROOT, get_data,
                     make_preprocessor)

MODELS = ROOT / "models"
RESULTS = ROOT / "results"

# five-fold cross validation that respects time order (train on past, validate on future)
CV = TimeSeriesSplit(n_splits=5)

# weather measurements used for clustering (no targets here)
CLUSTER_FEATURES = ["MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed", "Humidity3pm",
                    "Pressure3pm", "Cloud3pm", "TempRange"]


def pipe(model, **prep_options):
    return Pipeline([("prep", make_preprocessor(**prep_options)), ("model", model)])


def cv_score(model, X, y, task):
    scoring = "neg_root_mean_squared_error" if task == "regression" else "roc_auc"
    score = cross_val_score(model, X, y, cv=CV, scoring=scoring, n_jobs=-1).mean()
    return -score if task == "regression" else score


# ---------------------------------------------------------------------------
# Models and tuning
# ---------------------------------------------------------------------------
REGRESSORS = {
    "Linear Regression": (LinearRegression(), {}),
    "Decision Tree": (DecisionTreeRegressor(random_state=RANDOM_STATE),
                      {"model__max_depth": [5, 8, 12], "model__min_samples_leaf": [20, 50]}),
    "AdaBoost": (AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4),
                                   random_state=RANDOM_STATE),
                 {"model__n_estimators": [50, 100], "model__learning_rate": [0.1, 1.0]}),
}

CLASSIFIERS = {
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"model__C": [0.1, 1, 10]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                      {"model__max_depth": [5, 8, 12], "model__min_samples_leaf": [20, 50]}),
    "AdaBoost": (AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2),
                                    random_state=RANDOM_STATE),
                 {"model__n_estimators": [50, 100], "model__learning_rate": [0.1, 1.0]}),
}


def regression_metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return {"MAE": mean_absolute_error(y, pred), "MSE": mse, "RMSE": np.sqrt(mse),
            "R2": r2_score(y, pred)}


def classification_metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "Specificity": tn / (tn + fp), "ROC_AUC": roc_auc_score(y, prob)}


def train_supervised(models, train, test, task):
    target = REG_TARGET if task == "regression" else CLF_TARGET
    X_train, X_test = train[FEATURES], test[FEATURES]
    y_train, y_test = train[target], test[target]
    if task == "classification":
        y_train, y_test = (y_train == "Yes").astype(int), (y_test == "Yes").astype(int)

    fitted, rows, tuning_rows = {}, [], []
    for name, (model, grid) in models.items():
        default = pipe(model)
        default_cv = cv_score(default, X_train, y_train, task)

        scoring = "neg_root_mean_squared_error" if task == "regression" else "roc_auc"
        search = GridSearchCV(default, grid, cv=CV, scoring=scoring, n_jobs=-1)
        search.fit(X_train, y_train)
        tuned_cv = abs(search.best_score_)

        best = search.best_estimator_
        start = time.time()
        best.fit(X_train, y_train)
        train_time = time.time() - start
        start = time.time()
        pred = best.predict(X_test)
        predict_time = time.time() - start

        path = MODELS / "temp.joblib"
        joblib.dump(best, path)
        size_kb = path.stat().st_size / 1024
        path.unlink()

        if task == "regression":
            metrics = regression_metrics(y_test, pred)
        else:
            metrics = classification_metrics(y_test, pred, best.predict_proba(X_test)[:, 1])

        rows.append({"Model": name, "CV_score": tuned_cv, **metrics,
                     "Train_seconds": train_time, "Predict_seconds": predict_time,
                     "Size_KB": size_kb, "Best_params": str(search.best_params_)})
        tuning_rows.append({"Task": task, "Model": name, "Default_CV": default_cv,
                            "Tuned_CV": tuned_cv})
        fitted[name] = best
        print(f"  {task} - {name}: CV={tuned_cv:.4f}")

    table = pd.DataFrame(rows)
    # automatic model selection: best validation (CV) score, NOT the test score
    if task == "regression":
        best_name = table.loc[table["CV_score"].idxmin(), "Model"]
    else:
        best_name = table.loc[table["CV_score"].idxmax(), "Model"]
    table["Selected"] = table["Model"] == best_name
    return fitted, table, pd.DataFrame(tuning_rows), best_name


# ---------------------------------------------------------------------------
# Experiments (validation scores only, the test set is not used)
# ---------------------------------------------------------------------------
class OutlierCapper(BaseEstimator, TransformerMixin):
    """Cap extreme values. The limits are learned from the training fold only."""

    def __init__(self, method="iqr"):
        self.method = method

    def fit(self, X, y=None):
        data = X[NUMERIC_FEATURES]
        if self.method == "iqr":
            q1, q3 = data.quantile(0.25), data.quantile(0.75)
            self.low_, self.high_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        else:  # z-score
            mean, std = data.mean(), data.std()
            self.low_, self.high_ = mean - 3 * std, mean + 3 * std
        return self

    def transform(self, X):
        X = X.copy()
        X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].clip(self.low_, self.high_, axis=1)
        return X


def run_experiments(train):
    X = train[FEATURES]
    y_reg = train[REG_TARGET]
    y_clf = (train[CLF_TARGET] == "Yes").astype(int)
    rows = []

    def add(code, option, reg_model=None, clf_model=None, X_data=None):
        X_data = X if X_data is None else X_data
        reg_model = reg_model or pipe(LinearRegression())
        clf_model = clf_model or pipe(LogisticRegression(max_iter=2000))
        start = time.time()
        rows.append({"Experiment": code, "Option": option,
                     "Regression_RMSE": cv_score(reg_model, X_data, y_reg, "regression"),
                     "Classification_AUC": cv_score(clf_model, X_data, y_clf, "classification"),
                     "Seconds": round(time.time() - start, 1)})
        print(f"  {code} {option}")

    def both(**options):
        return {"reg_model": pipe(LinearRegression(), **options),
                "clf_model": pipe(LogisticRegression(max_iter=2000), **options)}

    # E01 missing values
    add("E01 Missing values", "Median imputation", **both(imputer="median"))
    add("E01 Missing values", "Mean imputation", **both(imputer="mean"))
    complete = X[NUMERIC_COLUMNS].notna().all(axis=1)
    rows.append({"Experiment": "E01 Missing values", "Option": "Drop incomplete rows",
                 "Regression_RMSE": cv_score(pipe(LinearRegression()), X[complete],
                                             y_reg[complete], "regression"),
                 "Classification_AUC": cv_score(pipe(LogisticRegression(max_iter=2000)),
                                                X[complete], y_clf[complete], "classification")})

    # E02 outliers
    add("E02 Outliers", "Keep all values")
    for method, label in [("iqr", "IQR capping"), ("zscore", "Z-score capping")]:
        add("E02 Outliers", label,
            reg_model=Pipeline([("cap", OutlierCapper(method)), ("prep", make_preprocessor()),
                                ("model", LinearRegression())]),
            clf_model=Pipeline([("cap", OutlierCapper(method)), ("prep", make_preprocessor()),
                                ("model", LogisticRegression(max_iter=2000))]))

    # E03 scaling (Logistic/Linear regression)
    add("E03 Scaling", "No scaling", **both(scaler=None))
    add("E03 Scaling", "Standardization", **both(scaler=StandardScaler()))
    add("E03 Scaling", "Min-Max", **both(scaler=MinMaxScaler()))

    # E04 features
    original = [c for c in NUMERIC_FEATURES if c not in NEW_FEATURES]
    add("E04 Features", "Original only", **both(numeric=original))
    add("E04 Features", "With engineered features")
    add("E04 Features", "Best 30 selected (SelectKBest)",
        reg_model=Pipeline([("prep", make_preprocessor()),
                            ("select", SelectKBest(f_regression, k=30)),
                            ("model", LinearRegression())]),
        clf_model=Pipeline([("prep", make_preprocessor()),
                            ("select", SelectKBest(f_classif, k=30)),
                            ("model", LogisticRegression(max_iter=2000))]))

    # E05 PCA
    add("E05 PCA", "Without PCA")
    add("E05 PCA", "With PCA (95% variance)",
        reg_model=Pipeline([("prep", make_preprocessor()), ("pca", PCA(n_components=0.95)),
                            ("model", LinearRegression())]),
        clf_model=Pipeline([("prep", make_preprocessor()), ("pca", PCA(n_components=0.95)),
                            ("model", LogisticRegression(max_iter=2000))]))

    # encoding comparison (one-hot vs ordinal)
    ordinal = make_preprocessor()
    ordinal.transformers[1] = ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]),
        CATEGORICAL_FEATURES)
    add("Encoding", "One-hot")
    add("Encoding", "Ordinal",
        reg_model=Pipeline([("prep", ordinal), ("model", LinearRegression())]),
        clf_model=Pipeline([("prep", ordinal), ("model", LogisticRegression(max_iter=2000))]))

    return pd.DataFrame(rows)


def study_depth(train):
    """Decision tree depth vs overfitting, and cost-complexity pruning."""
    X = train[FEATURES]
    y = (train[CLF_TARGET] == "Yes").astype(int)
    cut = int(len(train) * 0.8)
    rows = []
    options = [("max_depth", d) for d in [2, 4, 6, 8, 12, 16, None]]
    options += [("ccp_alpha", a) for a in [0.0001, 0.0005, 0.001]]
    for param, value in options:
        model = pipe(DecisionTreeClassifier(random_state=RANDOM_STATE, **{param: value}))
        model.fit(X.iloc[:cut], y.iloc[:cut])
        rows.append({"Parameter": param, "Value": str(value),
                     "Train_AUC": roc_auc_score(y.iloc[:cut], model.predict_proba(X.iloc[:cut])[:, 1]),
                     "Valid_AUC": roc_auc_score(y.iloc[cut:], model.predict_proba(X.iloc[cut:])[:, 1]),
                     "Leaves": model["model"].get_n_leaves()})
    return pd.DataFrame(rows)


def study_adaboost(train):
    """Effect of n_estimators and learning_rate."""
    X = train[FEATURES]
    y = (train[CLF_TARGET] == "Yes").astype(int)
    y_reg = train[REG_TARGET]
    cut = int(len(train) * 0.8)
    rows = []
    for rate in [0.01, 0.1, 1.0]:
        for n in [10, 50, 100, 200]:
            model = pipe(AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2),
                                            n_estimators=n, learning_rate=rate,
                                            random_state=RANDOM_STATE))
            model.fit(X.iloc[:cut], y.iloc[:cut])
            regressor = pipe(AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4),
                                               n_estimators=n, learning_rate=rate,
                                               random_state=RANDOM_STATE))
            regressor.fit(X.iloc[:cut], y_reg.iloc[:cut])
            error = mean_squared_error(y_reg.iloc[cut:], regressor.predict(X.iloc[cut:]))
            rows.append({"learning_rate": rate, "n_estimators": n,
                         "Valid_AUC": roc_auc_score(y.iloc[cut:],
                                                    model.predict_proba(X.iloc[cut:])[:, 1]),
                         "Valid_RMSE": np.sqrt(error)})
    return pd.DataFrame(rows)


def study_imbalance(train):
    """Only about 22% of the days are followed by rain: try class weights."""
    X = train[FEATURES]
    y = (train[CLF_TARGET] == "Yes").astype(int)
    cut = int(len(train) * 0.8)
    rows = []
    for name, weight in [("No class weights", None), ("Balanced class weights", "balanced")]:
        model = pipe(LogisticRegression(C=0.1, max_iter=2000, class_weight=weight))
        model.fit(X.iloc[:cut], y.iloc[:cut])
        prob = model.predict_proba(X.iloc[cut:])[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({"Option": name, **classification_metrics(y.iloc[cut:], pred, prob)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
def cluster_scores(data, labels):
    return {"Silhouette": silhouette_score(data, labels, sample_size=min(5000, len(data)),
                                           random_state=RANDOM_STATE),
            "Davies_Bouldin": davies_bouldin_score(data, labels),
            "Calinski_Harabasz": calinski_harabasz_score(data, labels)}


def train_clustering(train):
    prep = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())])
    data = prep.fit_transform(train[CLUSTER_FEATURES])

    # elbow + silhouette
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(data)
        rows.append({"k": k, "Inertia": km.inertia_, **cluster_scores(data, km.labels_)})
    k_table = pd.DataFrame(rows)

    # K = 4 is chosen from the elbow curve (silhouette is checked too)
    k = 4

    # E08 random vs k-means++ on 20 different seeds (n_init=1 to see the difference)
    rows = []
    for init in ["random", "k-means++"]:
        for seed in range(20):
            start = time.time()
            km = KMeans(n_clusters=k, init=init, n_init=1, random_state=seed).fit(data)
            rows.append({"init": init, "seed": seed, "Inertia": km.inertia_,
                         "Iterations": km.n_iter_, "Seconds": time.time() - start})
    init_table = pd.DataFrame(rows)

    start = time.time()
    kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE).fit(data)
    kmeans_time = time.time() - start

    # hierarchical clustering on a subset (it needs a lot of memory)
    subset = data[np.random.RandomState(RANDOM_STATE).choice(len(data), 3000, replace=False)]
    rows = []
    for method in ["ward", "complete", "average"]:
        start = time.time()
        labels = AgglomerativeClustering(n_clusters=k, linkage=method).fit_predict(subset)
        rows.append({"Method": f"Hierarchical ({method})", **cluster_scores(subset, labels),
                     "Sizes": str(np.bincount(labels).tolist()), "Seconds": time.time() - start})
    # E09: K-Means on exactly the same subset
    start = time.time()
    labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(subset)
    rows.insert(0, {"Method": "K-Means++", **cluster_scores(subset, labels),
                    "Sizes": str(np.bincount(labels).tolist()), "Seconds": time.time() - start})
    compare = pd.DataFrame(rows)

    profiles = train[CLUSTER_FEATURES].copy()
    profiles["Cluster"] = kmeans.labels_
    rain = (train[CLF_TARGET] == "Yes").astype(int)
    table = profiles.groupby("Cluster").mean()
    table["Days"] = profiles["Cluster"].value_counts()
    # only used to describe the clusters, not to create them
    table["RainTomorrow_%"] = rain.groupby(kmeans.labels_).mean() * 100

    pca = PCA(n_components=2).fit(data)
    np.save(RESULTS / "dendrogram_linkage.npy", linkage(subset[:300], method="ward"))
    joblib.dump({"prep": prep, "kmeans": kmeans, "pca": pca, "features": CLUSTER_FEATURES,
                 "profiles": table, "train_seconds": kmeans_time},
                MODELS / "clustering.joblib", compress=3)

    k_table.to_csv(RESULTS / "clustering_k.csv", index=False)
    init_table.to_csv(RESULTS / "clustering_init.csv", index=False)
    compare.to_csv(RESULTS / "clustering_compare.csv", index=False)
    table.to_csv(RESULTS / "cluster_profiles.csv")


def main():
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    train, test, report = get_data()
    print(report)
    (RESULTS / "data_report.json").write_text(json.dumps(report, indent=2))

    print("Training regression models...")
    reg_models, reg_table, reg_tuning, best_reg = train_supervised(REGRESSORS, train, test, "regression")
    print("Training classification models...")
    clf_models, clf_table, clf_tuning, best_clf = train_supervised(CLASSIFIERS, train, test, "classification")

    reg_table.to_csv(RESULTS / "regression_results.csv", index=False)
    clf_table.to_csv(RESULTS / "classification_results.csv", index=False)
    pd.concat([reg_tuning, clf_tuning]).to_csv(RESULTS / "tuning.csv", index=False)
    joblib.dump({"models": reg_models, "best": best_reg}, MODELS / "regression.joblib", compress=3)
    joblib.dump({"models": clf_models, "best": best_clf}, MODELS / "classification.joblib", compress=3)

    test.to_csv(RESULTS / "test_data.csv", index=False)

    print("Experiments...")
    # "No scaling" makes Logistic Regression converge slowly (part of experiment E03)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    run_experiments(train).to_csv(RESULTS / "experiments.csv", index=False)
    study_depth(train).to_csv(RESULTS / "tree_depth.csv", index=False)
    study_adaboost(train).to_csv(RESULTS / "adaboost_study.csv", index=False)
    study_imbalance(train).to_csv(RESULTS / "imbalance.csv", index=False)

    print("Clustering...")
    train_clustering(train)
    print("Done. Best models:", best_reg, "/", best_clf)


if __name__ == "__main__":
    main()
