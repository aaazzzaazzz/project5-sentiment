"""Check the three dev-selected configurations on all four grouped folds."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from baseline import build
from fusion import METHODS, combine
from ridge import metrics, predict
from split import group_ids, prepare


def compare(archive):
    folder = Path("outputs")
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    _, texts, y, views, parts = prepare(archive)
    pool = np.sort(np.r_[parts["fit"], parts["dev"]])
    with np.load(folder / "vision.npz") as z:
        groups = group_ids(texts[:len(y)], z["hashes"][:len(y)])
    folds = StratifiedGroupKFold(4, shuffle=True, random_state=43)
    results = {m: [] for m in METHODS}
    for i, (a, b) in enumerate(folds.split(pool, y[pool], groups[pool])):
        train, dev = pool[a], pool[b]
        text, image = build(texts, views, train, dev)
        for method in METHODS:
            c = config[method]
            raw = combine(text[config["text"]["view"]], image[config["image"]["view"]],
                          y[train], method, c["weight"], c["alpha"])
            pred = predict(raw, y[train], c["beta"])
            results[method].append(metrics(y[dev], pred))
            print(i + 1, len(dev), method, results[method][-1], flush=True)
        del text, image
    means = {m: float(np.mean([r["objective"] for r in rows])) for m, rows in results.items()}
    config["single_split"] = config["selected"]
    config["selected"] = max(means, key=means.get)
    print("Four-fold means", means, "Selected", config["selected"], flush=True)
    for name, data in (("folds", results), ("final", config)):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    compare(sys.argv[1])
