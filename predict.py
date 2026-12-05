"""Load the saved model and predict from feature values.

Usage: python predict.py 5.1 3.5 1.4 0.2
"""

import os
import sys

import joblib
import numpy as np
from sklearn.datasets import load_iris

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_model.joblib")


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    if not os.path.exists(MODEL_PATH):
        print("models/best_model.joblib not found: run train.py first")
        return 1
    features = np.array([[float(a) for a in argv]])
    model = joblib.load(MODEL_PATH)
    target_names = load_iris().target_names
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0] if hasattr(model, "predict_proba") else None
    print(f"predicted class: {target_names[pred]}")
    if proba is not None:
        for name, p in zip(target_names, proba):
            print(f"  {name:12s} {p:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
