"""Read the two manifests directly from the supplied archive."""
import argparse
import csv
from collections import Counter
from zipfile import ZipFile

LABELS = ("negative", "neutral", "positive")


def decode(raw):
    for encoding in ("utf-8-sig", "gb18030", "latin1"):
        try:
            return raw.decode(encoding).strip(), encoding
        except UnicodeDecodeError:
            continue


def manifest(z, name, allowed):
    rows = list(csv.reader(z.read("project5/" + name).decode("utf-8-sig").splitlines()))
    if rows.pop(0) != ["guid", "tag"] or not rows:
        raise ValueError(f"Invalid manifest: {name}")
    for guid, tag in rows:
        if not guid.isdecimal() or tag not in allowed:
            raise ValueError(f"Invalid row: {guid}, {tag}")
    return rows


def load(path, verbose=False):
    with ZipFile(path) as z:
        train = manifest(z, "train.txt", LABELS)
        test = manifest(z, "test_without_label.txt", ("null",))
        ids = [r[0] for r in train + test]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate guid within or across manifests")
        texts, counts = [], Counter()
        for key in ids:
            base = "project5/data/" + key
            z.getinfo(base + ".jpg")
            text, encoding = decode(z.read(base + ".txt"))
            counts[encoding] += 1
            texts.append(text)
        labels = [r[1] for r in train]
        if verbose:
            print("Train", len(train), Counter(labels), "Test", len(test))
            print("Decoding", counts, "Empty", texts.count(""))
            print("Unlisted images", sum(n.endswith(".jpg") for n in z.namelist()) - len(ids))
        return ids, texts, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    load(parser.parse_args().archive, verbose=True)
