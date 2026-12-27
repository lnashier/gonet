"""Trains scikit-learn models on the data written by "go run . export".

It saves each model's scores for the test data next to the exported files, for
"go run . compare" to measure. All settings are chosen on the validation data.
"""

import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

INPUTS = 29
SEEDS = 10

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "bin")


def read(name):
    """Returns the inputs and labels of a part. Each row ends with its label."""
    rows = np.fromfile(folder / f"{name}.f64", dtype="<f8").reshape(-1, INPUTS + 1)
    return rows[:, :-1].copy(), rows[:, -1].copy()


X, y = read("training")
X_val, y_val = read("validation")
X_test, _ = read("test")

scaler = StandardScaler().fit(X)
X_scaled, X_val_scaled = scaler.transform(X), scaler.transform(X_val)


def finish(name, seconds, model, scale):
    """Reports on a model and saves its scores for the test data."""
    prepare = scaler.transform if scale else (lambda rows: rows)

    def predict(rows):
        return model.predict_proba(prepare(rows))[:, 1]

    start = time.perf_counter()
    for i in range(1000):
        predict(X_test[i : i + 1])
    each = (time.perf_counter() - start) / 1000 * 1e6
    precision = average_precision_score(y_val, predict(X_val))
    print(f"{name}: trained in {seconds:.1f}s, validation average precision {precision:.4f}, "
          f"{each:.0f}µs per transaction", flush=True)
    predict(X_test).astype("<f8").tofile(folder / f"scores-{name}.f64")


def train_logistic():
    best = None
    for alpha in [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]:
        start = time.perf_counter()
        model = LogisticRegression(alpha=alpha, max_iter=1000).fit(X_scaled, y)
        seconds = time.perf_counter() - start
        precision = average_precision_score(y_val, model.predict_proba(X_val_scaled)[:, 1])
        print(f"  alpha {alpha}: {precision:.4f}")
        if best is None or precision > best[0]:
            best = precision, seconds, model
    finish("logistic-01", best[1], best[2], scale=True)


def train_boosting():
    best = None
    for rate in [0.05, 0.1]:
        for leaves in [7, 15, 31]:
            for l2 in [0, 10, 100, 1000]:
                start = time.perf_counter()
                model = HistGradientBoostingClassifier(
                    learning_rate=rate, max_leaf_nodes=leaves, l2_regularization=l2,
                    max_iter=1000, early_stopping=True, n_iter_no_change=20, random_state=1,
                ).fit(X, y, X_val=X_val, y_val=y_val)
                # Unlike the networks, it does not go back to its best round by
                # itself. Training again with that number of rounds does.
                rounds = max(1, int(np.argmax(model.validation_score_)))
                model = HistGradientBoostingClassifier(
                    learning_rate=rate, max_leaf_nodes=leaves, l2_regularization=l2,
                    max_iter=rounds, early_stopping=False, random_state=1,
                ).fit(X, y)
                seconds = time.perf_counter() - start
                precision = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
                print(f"  rate {rate}, leaves {leaves}, l2 {l2}, rounds {rounds}: {precision:.4f}")
                if best is None or precision > best[0]:
                    best = precision, seconds, model
    finish("boosting-01", best[1], best[2], scale=False)


def train_network(seed):
    """Trains a network with the same layers and settings as model.go.

    MLPClassifier would stop early on validation rows that it picks at random,
    so this trains one epoch at a time and applies the rule of gonet's Fit.
    """
    start = time.perf_counter()
    model = MLPClassifier(
        hidden_layer_sizes=(32, 16), activation="relu", solver="adam", alpha=0,
        learning_rate_init=0.003, batch_size=1024,
        # A generator, unlike a number, continues from epoch to epoch.
        # Otherwise every epoch would have the same order.
        random_state=np.random.RandomState(seed),
    )
    best_loss, best_epoch, best = np.inf, 0, None
    for epoch in range(1, 101):
        model.partial_fit(X_scaled, y, classes=[0, 1])
        loss = log_loss(y_val, model.predict_proba(X_val_scaled)[:, 1])
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best = deepcopy((model.coefs_, model.intercepts_))
        if epoch - best_epoch >= 10:
            break
    model.coefs_, model.intercepts_ = best
    finish(f"network-{seed:02d}", time.perf_counter() - start, model, scale=True)


train_logistic()
train_boosting()
for seed in range(1, SEEDS + 1):
    train_network(seed)
