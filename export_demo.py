"""Export the logistic-regression pipeline to docs/data.js for the static browser demo."""
import json, os
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
iris = load_iris()
xtr, xte, ytr, yte = train_test_split(iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42)
pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]).fit(xtr, ytr)
sc, clf = pipe.steps[0][1], pipe.steps[1][1]
out = {"features": list(iris.feature_names), "classes": list(map(str, iris.target_names)), "mean": sc.mean_.round(5).tolist(), "scale": sc.scale_.round(5).tolist(),
       "coef": clf.coef_.round(4).tolist(), "intercept": clf.intercept_.round(4).tolist(), "test_accuracy": round(float(pipe.score(xte, yte)), 4),
       "ranges": [[float(iris.data[:, i].min()), float(iris.data[:, i].max())] for i in range(4)],
       "samples": [[float(v) for v in iris.data[i]] + [int(iris.target[i])] for i in range(0, 150, 5)],
       "points": [[float(v) for v in iris.data[i]] + [int(iris.target[i])] for i in range(150)]}
os.makedirs("docs", exist_ok=True)
with open("docs/data.js", "w") as f:
    f.write("window.DEMO = " + json.dumps(out, separators=(",", ":")) + ";\n")
print(out["test_accuracy"])
