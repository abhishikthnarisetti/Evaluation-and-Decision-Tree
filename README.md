# Week 04 — Evaluation and Decision Tree

## Project overview
This practical evaluates decision-tree classification on scikit-learn's built-in Wine dataset, compares tree complexity, selects hyperparameters using cross-validation, evaluates once on a held-out test set, and calculates regression metrics on a separate numeric example.

## Setup and execution
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
python decision_tree_evaluation.py
python walkthrough/walkthrough.py
```

## Data provenance
The classification data comes from `sklearn.datasets.load_wine`, a built-in scikit-learn dataset (178 observations, 13 numeric features, 3 classes). No external data download or manually created labels are used.

## Split strategy and pipeline settings
- First split: stratified 80% development pool / 20% held-out test.
- Second split: stratified 75% / 25% within the development pool, producing 60% train, 20% development, and 20% test overall.
- `random_state=42` is used for reproducibility.
- Model: `DecisionTreeClassifier`, Gini criterion (scikit-learn default), with fixed random state.
- Five-fold `StratifiedKFold` is used for macro-F1 comparisons.
- Depths 1, 3, and 5 are compared on training folds.
- Shallow (depth 1) and unrestricted trees are compared on training and development scores.
- A grid of `max_depth` in `{1,2,3,4,5,None}` and `min_samples_leaf` in `{1,2,4}` is evaluated with stratified folds from the development pool (train + development data). The held-out test partition is not used for tuning.
- The selected model is refitted on train + development data and evaluated once on the held-out test set.

## Outputs
Run the script to generate the actual console output and `outputs/metrics.json`. The confusion-matrix and selected-tree plots are saved under `outputs/`.

## Key observations to discuss
1. An unrestricted tree can fit training data extremely well but may generalize less well; compare the printed train and development scores to observe overfitting.
2. The confusion matrix shows which wine classes are confused. The script prints one concrete misclassified test observation when an error occurs.
3. Macro F1 gives each class equal weight, so it is useful when class counts differ.
4. The final test set is not a tuning dataset. Repeatedly selecting hyperparameters based on test performance leaks information from the test set into model development and makes the final estimate optimistically biased. Cross-validation is used for selection; the test set is reserved for one final evaluation.

## Boundary and regression checks
The script separately calculates MAE, MSE, RMSE and R² on a four-value regression example. It also checks normal input, a single item, zero values, negative values, duplicates, empty input, and mismatched lengths. Empty and mismatched inputs are expected to raise clear `ValueError`s.

## Walkthrough note
`walkthrough/walkthrough.py` is intentionally isolated from the main assignment. The exact Sheet 3 walkthrough code/input was not included in the message available for this build, so this folder contains a standalone decision-tree walkthrough example. If Sheet 3 specifies different supplied inputs, substitute those exact values/code before claiming an exact reproduction.

## Recorded run (random_state=42)
The script was executed successfully in the build environment. The generated `outputs/run_output.txt` is the complete console record.

- Depth CV macro-F1 means (depth 1 / 3 / 5): **0.4315 / 0.8525 / 0.8610**.
- Grid-selected configuration: **max_depth=4, min_samples_leaf=1**, mean 5-fold macro-F1 **0.9058**.
- Held-out test accuracy: **0.9444**.
- Held-out test macro-F1: **0.9457**.
- Confusion matrix (true rows, predicted columns; class order class_0, class_1, class_2):
  `[[11, 1, 0], [0, 14, 0], [0, 1, 9]]`.
- Example mistake: one true `class_2` observation was predicted as `class_1`.
- Regression example: MAE **0.5000**, MSE **0.3750**, RMSE **0.6124**, R² **0.9486**.

The unrestricted tree achieved 1.0000 training accuracy and 0.9167 development accuracy, showing a train/development gap consistent with overfitting. The held-out test set was not used to choose the configuration.
