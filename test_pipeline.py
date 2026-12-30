"""Small regression tests, no course data or GPU required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from dataset import decode
from evaluate import write_test
from features import clean, text_kernels
from fusion import combine
from ridge import scores
from split import group_ids


class PipelineTests(unittest.TestCase):
    def test_encoding(self):
        for encoding in ["utf8", "gb18030"]:
            self.assertEqual(decode("开心…".encode(encoding))[0], "开心…")

    def test_no_duplicate_chain_crosses_folds(self):
        g = group_ids(["a", "a", "b", "c"], ["x", "y", "y", "z"])
        self.assertEqual(len(set(g[:3])), 1)
        self.assertNotEqual(g[0], g[3])

    def test_clean(self):
        self.assertEqual(clean("@abc #joy https://t.co/foo &amp; fun!"), "joy & fun!")

    def test_query_does_not_change_train_features(self):
        train = ["rain or sun", "sun and rain"]
        a = text_kernels(train, ["rain"])
        b = text_kernels(train, ["rain rain rain", "sun", "new"])
        for name in a:
            np.testing.assert_allclose(a[name][:2], b[name][:2])

    def test_early_equals_explicit_concatenation(self):
        rng = np.random.default_rng(73)
        t, i = rng.normal(size=(7, 3)), rng.normal(size=(7, 4))
        y = np.array([0, 1, 2, 0, 1])
        w = 0.25
        x = np.hstack([t * np.sqrt(w), i * np.sqrt(1 - w)])
        got = combine(t @ t[:5].T, i @ i[:5].T, y, "early", w, 2)
        np.testing.assert_allclose(got, scores(x @ x[:5].T, y, 2))

    def test_export_order_and_newlines(self):
        with TemporaryDirectory() as folder:
            source, dest = Path(folder) / "input.zip", Path(folder) / "test.txt"
            with ZipFile(source, "w") as z:
                z.writestr("project5/test_without_label.txt", b"guid,tag\r\n7,null\r\n3,null")
            write_test(source, dest, ["7", "3"], [1, 2])
            self.assertEqual(dest.read_bytes(), b"guid,tag\r\n7,neutral\r\n3,positive")
            with self.assertRaises(ValueError):
                write_test(source, dest, ["3", "7"], [1, 2])


if __name__ == "__main__":
    unittest.main()
