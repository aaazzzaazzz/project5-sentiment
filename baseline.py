"""Tune single-modality baselines on the development subset."""
import json
import sys
from pathlib import Path

from features import image_kernel, text_kernels
from ridge import metrics, predict, scores
from split import prepare

ALPHAS = (0.1, 0.5, 2.0)
BETAS = (0, 0.25, 0.5, 0.75, 1.0)


def candidates(raw, train_y, dev_y, **config):
    return [dict(**config, beta=b, **metrics(dev_y, predict(raw, train_y, b)))
            for b in BETAS]


def best(rows):
    return max(rows, key=lambda r: r["objective"])


def tune(kernels, y, dev_y):
    rows = []
    for name, kernel in kernels.items():
        per_view = []
        for alpha in ALPHAS:
            raw = scores(kernel, y, alpha)
            per_view += candidates(raw, y, dev_y, view=name, alpha=alpha)
        print(best(per_view), flush=True)
        rows += per_view
    return rows


def build(texts, views, train, query):
    text = text_kernels(texts[train], texts[query])
    image = {name: image_kernel(x, train, query) for name, x in views.items()}
    return text, image


if __name__ == "__main__":
    _, texts, y, views, parts = prepare(sys.argv[1])
    tr, dev = parts["fit"], parts["dev"]
    text, image = build(texts, views, tr, dev)
    grid = {k: tune(x, y[tr], y[dev]) for k, x in [("text", text), ("image", image)]}
    Path("outputs/baseline.json").write_text(json.dumps(grid, indent=2), encoding="utf8")
