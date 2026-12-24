from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

data = load_wine()
X, y = data.data, data.target
X_train_dev, X_test, y_train_dev, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_dev, y_train, y_dev = train_test_split(
    X_train_dev, y_train_dev, test_size=0.25, random_state=42,
    stratify=y_train_dev
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("DATASET: sklearn load_wine")
print(f"Samples={len(y)} Features={X.shape[1]} Classes={list(data.target_names)}")
print(f"Split sizes: train={len(y_train)}, development={len(y_dev)}, test={len(y_test)}")
print("Split strategy: stratified 60/20/20; random_state=42")
print("\nDEPTH COMPARISON (5-fold CV on training partition)")
depth_scores = {}
for depth in (1, 3, 5):
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
    depth_scores[depth] = float(scores.mean())
    print(f"max_depth={depth}: fold_macro_f1={np.round(scores, 4).tolist()} mean={scores.mean():.4f}")

print("\nSHALLOW VS UNRESTRICTED")
for label, depth in (("shallow", 1), ("unrestricted", None)):
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    print(f"{label}: train_accuracy={accuracy_score(y_train, model.predict(X_train)):.4f}, "
          f"development_accuracy={accuracy_score(y_dev, model.predict(X_dev)):.4f}, "
          f"train_macro_f1={f1_score(y_train, model.predict(X_train), average='macro'):.4f}, "
          f"development_macro_f1={f1_score(y_dev, model.predict(X_dev), average='macro'):.4f}")

print("\nDEPTH / LEAF GRID (development folds)")
grid_rows = []
for depth in (1, 2, 3, 4, 5, None):
    for leaf in (1, 2, 4):
        model = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=42)
        scores = cross_val_score(model, X_train_dev, y_train_dev, cv=cv, scoring="f1_macro")
        row = {"max_depth": depth, "min_samples_leaf": leaf, "mean_cv_macro_f1": float(scores.mean())}
        grid_rows.append(row)
        print(f"depth={str(depth):>4}, min_samples_leaf={leaf}: "
              f"folds={np.round(scores, 4).tolist()} mean={scores.mean():.4f}")

best = max(grid_rows, key=lambda r: (r["mean_cv_macro_f1"], -999 if r["max_depth"] is None else -r["max_depth"], -r["min_samples_leaf"]))
print("\nSELECTED CONFIGURATION")
print(json.dumps(best, indent=2))

# Refit only on train+development after selection, then evaluate once on held-out test.
final_model = DecisionTreeClassifier(
    max_depth=best["max_depth"],
    min_samples_leaf=best["min_samples_leaf"],
    random_state=42
)
final_model.fit(X_train_dev, y_train_dev)
y_pred = final_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
macro_f1 = f1_score(y_test, y_pred, average="macro")
report = classification_report(y_test, y_pred, target_names=data.target_names, output_dict=True, zero_division=0)

print("\nHELD-OUT TEST RESULTS")
print("Confusion matrix (rows=true, columns=predicted; class order 0,1,2):")
print(cm)
print(f"Accuracy={accuracy_score(y_test, y_pred):.4f}")
print(f"Macro F1={macro_f1:.4f}")
print("Per-class precision / recall / F1:")
for name in data.target_names:
    item = report[name]
    print(f"{name}: precision={item['precision']:.4f}, recall={item['recall']:.4f}, f1={item['f1-score']:.4f}")

errors = np.argwhere((y_test != y_pred))
if len(errors):
    i = int(errors[0, 0])
    true_label, predicted_label = int(y_test[i]), int(y_pred[i])
    print(f"Example class error: test row {i} was {data.target_names[true_label]} "
          f"but predicted {data.target_names[predicted_label]}.")
else:
    print("No class errors occurred on this test split; inspect confusion matrix for confirmation.")

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues")
ax.set(
    xticks=np.arange(3), yticks=np.arange(3),
    xticklabels=data.target_names, yticklabels=data.target_names,
    xlabel="Predicted label", ylabel="True label",
    title="Wine Decision Tree — Held-out Test Confusion Matrix"
)
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(18, 9))
plot_tree(final_model, feature_names=data.feature_names, class_names=data.target_names,
          filled=True, rounded=True, fontsize=7, ax=ax)
fig.tight_layout()
fig.savefig(OUT / "selected_tree.png", dpi=160)
plt.close(fig)

# Separate regression-metric exercise on a small numeric example.
actual = np.array([3.0, -0.5, 2.0, 7.0])
predicted = np.array([2.5, 0.0, 2.0, 8.0])
mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = float(np.sqrt(mse))
r2 = r2_score(actual, predicted)
print("\nSEPARATE REGRESSION EXAMPLE")
print(f"actual={actual.tolist()} predicted={predicted.tolist()}")
print(f"MAE={mae:.4f} MSE={mse:.4f} RMSE={rmse:.4f} R2={r2:.4f}")

# Boundary checks for the small numeric metric helper.
def regression_metrics(actual_values, predicted_values):
    if len(actual_values) == 0 or len(predicted_values) == 0:
        raise ValueError("Inputs must not be empty.")
    if len(actual_values) != len(predicted_values):
        raise ValueError("Actual and predicted lengths must match.")
    return mean_absolute_error(actual_values, predicted_values), mean_squared_error(actual_values, predicted_values)

print("\nBOUNDARY TESTS")
tests = [
    ("normal numeric input", lambda: regression_metrics([1, 2], [1, 3])),
    ("single item", lambda: regression_metrics([5], [4])),
    ("zero values", lambda: regression_metrics([0, 0], [0, 0])),
    ("negative values", lambda: regression_metrics([-2, -1], [-1, -1])),
    ("duplicate values", lambda: regression_metrics([2, 2], [2, 3])),
    ("empty input", lambda: regression_metrics([], [])),
    ("length mismatch", lambda: regression_metrics([1, 2], [1])),
]
for name, fn in tests:
    try:
        result = fn()
        print(f"{name}: PASS -> {result}")
    except ValueError as exc:
        print(f"{name}: EXPECTED ERROR -> {exc}")

summary = {
    "dataset": "scikit-learn load_wine",
    "split": "stratified 60/20/20, random_state=42",
    "depth_cv_means": depth_scores,
    "selected_configuration": best,
    "test_confusion_matrix": cm.tolist(),
    "test_macro_f1": float(macro_f1),
    "test_accuracy": float(accuracy_score(y_test, y_pred)),
    "per_class": {name: {k: float(v) for k, v in report[name].items() if k in ("precision", "recall", "f1-score", "support")} for name in data.target_names},
    "regression": {"mae": float(mae), "mse": float(mse), "rmse": rmse, "r2": float(r2)}
}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
