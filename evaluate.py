"""Evaluate fixed configurations, refit on all labels and write predictions."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from baseline import build
from dataset import LABELS
from fusion import METHODS, combine
from ridge import metrics, predict, scores
from split import prepare


def infer(texts, views, y, train, query, config, compare=False):
    text, image = build(texts, views, train, query)
    kt, ki = text[config["text"]["view"]], image[config["image"]["view"]]
    del text, image
    fit_y = y[train]
    chosen = config["selected"]
    pred = {}
    for name in METHODS if compare else (chosen,):
        c = config[name]
        raw = combine(kt, ki, fit_y, name, c["weight"], c["alpha"])
        pred[name] = predict(raw, fit_y, c["beta"])
        if name == chosen and compare:
            pred["no_correction"] = predict(raw, fit_y, 0)
    if compare:
        c = config[chosen]
        for name, k in (("text", kt), ("image", ki)):
            opt = config[name]
            pred[name] = predict(scores(k, fit_y, opt["alpha"]), fit_y, opt["beta"])
            # Keep the selected hyperparameters and retrain with one feature block.
            w = c["weight"] if name == "text" else 1 - c["weight"]
            reduced = k if chosen == "late" else w * k
            pred[name + "_only"] = predict(scores(reduced, fit_y, c["alpha"]), fit_y, c["beta"])
            # Mask a modality at inference only, retaining the original training kernel.
            masked = (ki if name == "text" else kt).copy()
            masked[len(train):] = 0
            pair = (kt, masked) if name == "text" else (masked, ki)
            if chosen == "late":
                raw = scores(k, fit_y, c["alpha"])
            else:
                raw = combine(*pair, fit_y, chosen, c["weight"], c["alpha"])
            pred[name + "_visible"] = predict(raw, fit_y, c["beta"])
        pred["majority"] = np.full(len(query), np.bincount(fit_y).argmax())
    return pred


def evaluate(ids, texts, y, views, parts, config, folder):
    train = np.sort(np.r_[parts["fit"], parts["dev"]])
    val = parts["val"]
    predictions = infer(texts, views, y, train, val, config, compare=True)
    stats = {}
    for key, pred in predictions.items():
        result = metrics(y[val], pred)
        print(key, result, flush=True)
        stats[key] = dict(**result, confusion=confusion_matrix(y[val], pred).tolist(),
                          report=classification_report(y[val], pred, target_names=LABELS,
                                                       output_dict=True, zero_division=0))
    (folder / "metrics.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    with (folder / "validation.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["guid", "truth", *predictions])
        for key, row in zip(ids[val], zip(y[val], *predictions.values())):
            writer.writerow([key, *(LABELS[i] for i in row)])


def write_test(archive, path, ids, pred):
    with ZipFile(archive) as z:
        original = z.read("project5/test_without_label.txt").decode("utf-8-sig")
    labels = [LABELS[i] for i in pred]
    if len(ids) != len(labels) or original.splitlines() != ["guid,tag", *(f"{i},null" for i in ids)]:
        raise ValueError("Test rows must exactly follow the original manifest")
    lines = original.splitlines(keepends=True)
    data = lines[0] + "".join(line.replace(",null", "," + tag)
                              for line, tag in zip(lines[1:], labels))
    path.write_bytes(data.encode("utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args = parser.parse_args()
    folder = Path("outputs")
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    ids, texts, y, views, parts = prepare(args.archive)
    evaluate(ids, texts, y, views, parts, config, folder)
    test = np.arange(len(y), len(ids))
    pred = infer(texts, views, y, np.arange(len(y)), test, config)[config["selected"]]
    write_test(args.archive, folder / "test.txt", ids[test], pred)
    print("Test counts", dict(zip(LABELS, np.bincount(pred, minlength=3).tolist())))


if __name__ == "__main__":
    main()
