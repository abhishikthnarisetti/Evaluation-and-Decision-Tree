"""
Separate walkthrough folder.
This is a small, self-contained demonstration of fitting and inspecting a decision tree.
The exact Sheet 3 source input was not present in the task message; replace this example
with the Sheet 3 supplied code/data if your portal sheet contains a different walkthrough.
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# Tiny supplied-style numeric example: study hours -> pass/fail label.
X = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([0, 0, 0, 1, 1, 1])

model = DecisionTreeClassifier(max_depth=2, random_state=42)
model.fit(X, y)

print("Walkthrough input (study_hours):", X.ravel().tolist())
print("Walkthrough labels (0=fail, 1=pass):", y.tolist())
print("Training predictions:", model.predict(X).tolist())
print("Prediction for 3.5 study hours:", int(model.predict([[3.5]])[0]))
print("Tree depth:", model.get_depth())
print("Number of leaves:", model.get_n_leaves())
