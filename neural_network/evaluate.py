import numpy as np
from .forward import forward_propagation


def predict(network, X, threshold=None):
    """Predict target values for X.

    Returns the failure probabilities (shape: n_samples,) when threshold is None,
    otherwise returns 0/1 class labels using the given threshold.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    _, output = forward_propagation(network, X)
    probabilities = np.asarray(output).flatten()

    if threshold is None:
        return probabilities
    return (probabilities >= threshold).astype(int)


def evaluate(network, X, y, threshold=0.5):
    """Evaluate a binary classifier and return a dictionary of metrics."""
    y = np.asarray(y).flatten()
    predictions = predict(network, X, threshold)

    tp = int(((predictions == 1) & (y == 1)).sum())
    fp = int(((predictions == 1) & (y == 0)).sum())
    fn = int(((predictions == 0) & (y == 1)).sum())
    tn = int(((predictions == 0) & (y == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
