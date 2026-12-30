"""Check group separation, logged metrics and exact output format."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from dataset import LABELS
from ridge import metrics
from split import prepare


def verify(archive):
    ids, texts, y, _, parts = prepare(archive)
    folder = Path("outputs")
    with np.load(folder / "vision.npz") as data:
        for k in ("averaged", "center"):
            assert data[k].shape == (len(ids), 768) and np.isfinite(data[k]).all()
        for values in (texts, data["hashes"]):
            seen = set()
            for idx in parts.values():
                assert seen.isdisjoint(values[idx])
                seen.update(values[idx])
    assert sorted(np.concatenate(list(parts.values()))) == list(range(len(y)))
    with (folder / "validation.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [row["guid"] for row in rows] == ids[parts["val"]].tolist()
    truth = [LABELS.index(r["truth"]) for r in rows]
    assert truth == y[parts["val"]].tolist()
    stats = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    for name, result in stats.items():
        values = metrics(truth, [LABELS.index(r[name]) for r in rows])
        for key, value in values.items():
            assert abs(value - result[key]) < 1e-10
    with ZipFile(archive) as z:
        template = z.read("project5/test_without_label.txt")
    output = (folder / "test.txt").read_bytes()
    restored = output
    for label in LABELS:
        restored = restored.replace(b"," + label.encode(), b",null")
    assert restored == template
    labels = [row.split(",")[1] for row in output.decode().splitlines()[1:]]
    assert len(labels) == len(ids) - len(y) and set(labels) <= set(LABELS)
    print("Verified group separation, validation metrics and test rows:", Counter(labels))


if __name__ == "__main__":
    verify(sys.argv[1])
