"""Regression checks for synthetic data, validation and participant separation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import loocv_fisher_svm as engine


class Safeguards(unittest.TestCase):
    def test_headers_and_identifiers(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "fixture.csv"
            source.write_text("ID,Group,group,F\na,0,0,1\nb,1,1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                engine._read_local_table(source)
        with self.assertRaises(ValueError):
            engine._validate_features(pd.DataFrame({"SubjectID": [1, 2]}), ["SubjectID"])

    def test_fisher_reference(self):
        scores = engine.compute_fisher_scores(np.array([[0], [2], [4], [6]]), np.array([0, 0, 1, 1]))
        np.testing.assert_allclose(scores, [4.0])

    def test_fold_counts_and_labels(self):
        X = np.random.default_rng(42).normal(size=(16, 3))
        y = np.arange(16) % 2
        names = ["A", "B", "C"]
        for function in (engine.run_nested_loocv, engine.run_loocv_fisher_svm):
            with self.assertRaises(ValueError):
                function(X, y + 0.05, names)
        result = engine.run_nested_loocv(X, y, names, max_features=2)
        self.assertEqual(len(result.selected_sizes), 16)
        self.assertEqual(sum(result.selected_sizes), sum(result.selection_frequency.values()))


if __name__ == "__main__":
    unittest.main()
