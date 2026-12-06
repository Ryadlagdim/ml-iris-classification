# Iris Classification (scikit-learn)

**Live demo:** [https://ryadlagdim.github.io/ml-iris-classification/](https://ryadlagdim.github.io/ml-iris-classification/) (static browser demo of this project, see the note below)


A complete, tested machine learning pipeline on the classic Iris dataset: three classifiers compared with stratified cross-validation, the best one saved and served by a small prediction CLI.


## Live demo (static)

GitHub Pages cannot run Python, so the `docs/` folder holds a static, in-browser demo of this project. It is responsive (checked at 375, 768 and 1280 px) and has its own visual style. The model or results come from this project's own Python code: `export_demo.py` writes `docs/data.js`, and `tests/` check the browser code against the Python output. The data is synthetic, so this is a teaching demo, not a benchmark.

![Desktop](screenshots/demo-desktop.png)

<img src="screenshots/demo-mobile.png" alt="Mobile view" width="260">

Run the demo checks with `node tests/test_demo_*.js` (or `node tests/test_js_port.js` for the CSV cleaner).

## Screenshots

![Training and prediction](screenshots/training.png)

_Captured from a real run._

## Results (committed in `models/results.json`)

| Model | CV accuracy | Test accuracy |
| --- | --- | --- |
| Logistic regression | 0.958 ± 0.026 | 0.933 |
| Random forest | 0.950 ± 0.031 | 0.900 |
| **SVM (RBF)** | **0.967 ± 0.017** | **0.967** |

## What it shows

- `Pipeline` usage (scaling inside the pipeline, so no data leakage)
- Stratified train/test split and stratified 5-fold cross-validation
- Model comparison and selection on CV score, not a single lucky split
- Model persistence with joblib and a clean separation between training and inference

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python train.py                       # trains, compares, saves models/best_model.joblib
python predict.py 5.1 3.5 1.4 0.2     # sepal/petal measurements -> predicted species
```

## Tests

```bash
python tests/test_training.py
```

Verifies every model beats 80% test accuracy, the training script writes its artifacts, and the prediction CLI classifies a known setosa sample correctly.

## Structure

```
train.py              # training + evaluation + model selection
predict.py            # inference CLI
models/               # best_model.joblib + results.json (generated)
tests/test_training.py
```
