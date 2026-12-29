"""Trains scikit-learn models on the data written by "go run . export".

It chooses all settings on the validation data, and prints the same measures as
"go run . test".
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "bin")
columns = int(sys.argv[2]) if len(sys.argv) > 2 else 38


def read(name):
    """Returns the inputs and labels of a part. Each row ends with its label."""
    rows = np.fromfile(folder / f"{name}.f64", dtype="<f8").reshape(-1, columns + 1)
    return rows[:, :-1].copy(), rows[:, -1].copy()


X, y = read("training")
X_val, y_val = read("validation")
X_test, y_test = read("test")


def measures(model, X, y):
    scores = model.predict_proba(X)[:, 1]
    top = np.argsort(-scores, kind="stable")[: len(y) // 10]
    return (f"{100 * y[top].mean():.1f} in 100 buy, average precision {average_precision_score(y, scores):.3f}, "
            f"ROC AUC {roc_auc_score(y, scores):.3f}")


def best(name, models):
    """Reports on the model with the best average precision on the validation data."""
    fitted = [model.fit(X, y) for model in models]
    model = max(fitted, key=lambda m: average_precision_score(y_val, m.predict_proba(X_val)[:, 1]))
    print(f"{name}: {model}")
    print(f"  validation: {measures(model, X_val, y_val)}")
    print(f"  test: {measures(model, X_test, y_test)}")


best("Logistic regression", [LogisticRegression(alpha=alpha, max_iter=2000) for alpha in [0.1, 1, 10, 100, 1000, 10000, 100000]])
best("Gradient boosting", [
    HistGradientBoostingClassifier(learning_rate=rate, max_leaf_nodes=leaves, max_iter=rounds, early_stopping=False, random_state=1)
    for rate in [0.03, 0.1]
    for leaves in [7, 15, 31]
    for rounds in [30, 100, 300]
])
