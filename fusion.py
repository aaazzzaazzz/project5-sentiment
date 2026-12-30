"""Compare feature fusion, score fusion and a cross-modal product kernel."""
import json
import sys
from pathlib import Path

from baseline import ALPHAS, best, build, candidates, tune
from ridge import scores
from split import prepare

WEIGHTS = (0.25, 0.5, 0.75)
METHODS = ("early", "late", "interaction")


def combine(text, image, y, method, weight, alpha):
    if method == "late":
        return weight * scores(text, y, alpha) + (1 - weight) * scores(image, y, alpha)
    fused = weight * text + (1 - weight) * image
    if method == "interaction":
        # Dot product of tensor product features without storing each outer product.
        fused += 0.5 * text * image
    elif method != "early":
        raise ValueError(method)
    return scores(fused, y, alpha)


def select(texts, views, train, dev, y):
    text, image = build(texts, views, train, dev)
    fit_y, dev_y = y[train], y[dev]
    grid = {"text": tune(text, fit_y, dev_y), "image": tune(image, fit_y, dev_y)}
    kt = text[best(grid["text"])["view"]]
    ki = image[best(grid["image"])["view"]]
    for method in METHODS:
        rows = []
        for alpha in ALPHAS:
            for weight in WEIGHTS:
                raw = combine(kt, ki, fit_y, method, weight, alpha)
                rows += candidates(raw, fit_y, dev_y, alpha=alpha, weight=weight)
        print(method, best(rows), flush=True)
        grid[method] = rows
    config = {name: best(rows) for name, rows in grid.items()}
    config["selected"] = max(METHODS, key=lambda m: config[m]["objective"])
    print("Selected on dev:", config["selected"])
    return config, grid


if __name__ == "__main__":
    _, texts, y, views, parts = prepare(sys.argv[1])
    config, grid = select(texts, views, parts["fit"], parts["dev"], y)
    for name, data in (("config", config), ("grid", grid)):
        Path(f"outputs/{name}.json").write_text(json.dumps(data, indent=2), encoding="utf8")
