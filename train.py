"""Train and compare classifiers on the Iris dataset.

Loads Iris (built into scikit-learn), splits train/test with stratification,
trains three models with pipelines, evaluates them and saves the best one.
"""

import json
import os

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = {
    "logistic_regression": lambda: Pipeline(
        [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]
    ),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "svm": lambda: Pipeline(
        [("scale", StandardScaler()), ("clf", SVC(kernel="rbf", probability=True, random_state=42))]
    ),
}

OUT_DIR = os.path.join(os.path.dirname(__file__), "models")


def evaluate(models, x_train, x_test, y_train, y_test):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, make in models.items():
        model = make()
        cv_scores = cross_val_score(model, x_train, y_train, cv=cv, scoring="accuracy")
        model.fit(x_train, y_train)
        results[name] = {
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(model.score(x_test, y_test)), 4),
            "model": model,
        }
    return results


def main():
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42
    )
    results = evaluate(MODELS, x_train, x_test, y_train, y_test)

    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    for name, r in results.items():
        summary[name] = {k: v for k, v in r.items() if k != "model"}
        print(f"{name:22s} cv={r['cv_accuracy_mean']:.3f}±{r['cv_accuracy_std']:.3f} "
              f"test={r['test_accuracy']:.3f}")

    best_name = max(results, key=lambda n: results[n]["cv_accuracy_mean"])
    joblib.dump(results[best_name]["model"], os.path.join(OUT_DIR, "best_model.joblib"))
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump({"best": best_name, "results": summary}, fh, indent=2)
    print(f"\nbest model: {best_name} (saved to models/best_model.joblib)")


if __name__ == "__main__":
    main()
