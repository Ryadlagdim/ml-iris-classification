import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from train import MODELS, evaluate


class TrainingTests(unittest.TestCase):
    def test_models_beat_chance(self):
        iris = load_iris()
        x_train, x_test, y_train, y_test = train_test_split(
            iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42
        )
        results = evaluate(MODELS, x_train, x_test, y_train, y_test)
        for name, r in results.items():
            self.assertGreater(r["test_accuracy"], 0.8, f"{name} underperforms")

    def test_train_script_writes_artifacts(self):
        repo = os.path.join(os.path.dirname(__file__), "..")
        subprocess.run([sys.executable, "train.py"], cwd=repo, check=True, capture_output=True)
        results_path = os.path.join(repo, "models", "results.json")
        model_path = os.path.join(repo, "models", "best_model.joblib")
        self.assertTrue(os.path.exists(results_path))
        self.assertTrue(os.path.exists(model_path))
        data = json.load(open(results_path))
        self.assertIn(data["best"], MODELS)
        self.assertEqual(set(data["results"]), set(MODELS))

    def test_predict_script(self):
        repo = os.path.join(os.path.dirname(__file__), "..")
        proc = subprocess.run(
            [sys.executable, "predict.py", "5.1", "3.5", "1.4", "0.2"],
            cwd=repo, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("setosa", proc.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
