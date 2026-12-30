"""Three-output ridge classifier, solved in sample space."""
import numpy as np
from scipy.linalg import solve
from sklearn.metrics import accuracy_score, f1_score


def scores(kernel, y, alpha):
    n = len(y)
    gram = kernel[:n] + 1.0  # constant feature
    gram.flat[::n + 1] += alpha
    coeff = solve(gram, np.eye(3)[y], assume_a="pos", check_finite=True)
    return (kernel[n:] + 1.0) @ coeff


def predict(raw, y, beta):
    prior = np.bincount(y, minlength=3) / len(y)
    return (raw / prior**beta).argmax(axis=1)


def metrics(truth, pred):
    acc = float(accuracy_score(truth, pred))
    macro = float(f1_score(truth, pred, average="macro", zero_division=0))
    return {"accuracy": acc, "macro_f1": macro, "objective": (acc + macro) / 2}
