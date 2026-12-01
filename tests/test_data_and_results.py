"""Run with: python -m unittest discover -s tests -v

These tests exercise leakage controls, token preparation, archive safety and
recorded metrics. They do not substitute for GPU training validation.
"""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (read_articles, split_training, build_vocabulary,
                      clean_news_text, extract_dataset, text_key)
from src.reporting import metrics_from_confusion

ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    def test_duplicates_stay_together_and_split_is_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"Class Index": label, "Title": f"topic {label} story {i}",
                     "Description": f"content {label} {i}"}
                    for label in range(1, 5) for i in range(40)]
            rows.append(rows[0].copy())
            path = root / "train.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            frame = read_articles(path)
            train, validation = split_training(frame, path, root / "metadata")
            self.assertFalse(set(train.text_group) & set(validation.text_group))
            train_again, validation_again = split_training(frame, path, root / "metadata")
            self.assertEqual(train.source_row.tolist(), train_again.source_row.tolist())
            self.assertEqual(validation.source_row.tolist(), validation_again.source_row.tolist())
            self.assertEqual(len(train) + len(validation), len(frame))
            # Modifying the original file must invalidate saved assignments.
            path.write_text(path.read_text() + "\n")
            with self.assertRaises(ValueError):
                split_training(frame, path, root / "metadata")

    def test_vocabulary_never_sees_validation_only_words(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = pd.DataFrame({"text": ["training training", "known known"]})
            vocabulary = build_vocabulary(frame, Path(directory))
            self.assertIn("training", vocabulary)
            self.assertNotIn("validationonly", vocabulary)
            self.assertEqual(vocabulary["<pad>"], 0)
            self.assertEqual(vocabulary["<unk>"], 1)

    def test_source_entities_and_group_normalisation(self):
        self.assertEqual(clean_news_text("It #39;s #36;46 &#151; fine"), "It 's $46 — fine")
        self.assertEqual(text_key("HELLO  world"), text_key(" hello world "))

    def test_archive_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("../escape.csv", "unsafe")
            with self.assertRaises(ValueError):
                extract_dataset(path, Path(directory) / "out")


class RecordedResultTests(unittest.TestCase):
    def test_confusion_matrices_agree_with_recorded_metrics(self):
        results = pd.read_csv(ROOT / "results/recorded/final_test_comparison.csv").set_index("experiment_id")
        for name in ["RNN-004", "TRANS-002"]:
            matrix = pd.read_csv(ROOT / f"results/recorded/{name}_confusion_matrix.csv", index_col=0).to_numpy()
            self.assertEqual(matrix.sum(), 7600)
            np.testing.assert_array_equal(matrix.sum(axis=1), [1900] * 4)
            metrics = metrics_from_confusion(matrix)
            self.assertAlmostEqual(metrics["accuracy"], results.loc[name, "test_accuracy"], places=10)
            self.assertAlmostEqual(metrics["macro_f1"], results.loc[name, "test_macro_f1"], places=10)

    def test_known_demo_failure_is_retained(self):
        demo = pd.read_csv(ROOT / "results/recorded/workplace_automation_demo.csv")
        tennis = demo.loc[demo.title.str.contains("Tennis")].iloc[0]
        self.assertEqual(tennis.intended_desk, "Sports")
        self.assertEqual(tennis.suggested_desk, "World")


if __name__ == "__main__":
    unittest.main()
