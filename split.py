"""Keep exact duplicates together, including chains of text/image matches."""
from collections import Counter

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from dataset import LABELS, load


def group_ids(texts, hashes):
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for values in (texts, hashes):
        first = {}
        for i, value in enumerate(values):
            j = first.setdefault(value, i)
            parent[root(i)] = root(j)
    return np.array([root(i) for i in range(len(texts))])


def prepare(archive, cache="outputs/vision.npz"):
    ids, texts, labels = load(archive)
    y = np.array([LABELS.index(label) for label in labels])
    with np.load(cache) as data:
        if not np.array_equal(ids, data["ids"]):
            raise ValueError("Cache order differs from manifests. Run vision.py again.")
        views = {k: data[k] for k in ("center", "averaged")}
        groups = group_ids(texts[:len(y)], data["hashes"][:len(y)])
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    pool, val = next(outer.split(y, y, groups))
    inner = StratifiedGroupKFold(4, shuffle=True, random_state=43)
    a, b = next(inner.split(pool, y[pool], groups[pool]))
    parts = {"fit": pool[a], "dev": pool[b], "val": val}
    print("Groups", len(set(groups)))
    for name, idx in parts.items():
        print(name, len(idx), Counter(y[idx].tolist()))
    return np.array(ids), np.array(texts), y, views, parts


if __name__ == "__main__":
    import sys
    prepare(sys.argv[1])
