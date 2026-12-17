"""Model-free checks for the paired BERTopic experiment."""

import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).parents[1] / "experiments"), *sys.path]):
    compare = importlib.import_module("bertopic_compare")
    newsgroups = importlib.import_module("bertopic_newsgroups")


class NaturalCorpusTest(unittest.TestCase):
    def test_bounded_excerpt_preserves_complete_leading_sentences(self):
        prefix = " ".join(["word"] * 230) + "."
        tail = " ".join(["more"] * 40) + "."
        self.assertEqual(
            newsgroups.bounded_excerpt(f"{prefix} {tail}", lambda text: len(text.split()) + 2),
            (prefix, 232),
        )
        self.assertIsNone(newsgroups.bounded_excerpt("One short sentence.", lambda _: 5))

    def test_reference_agreement_is_invariant_to_topic_ids(self):
        documents = [{"expected_theme": group} for group in ("a", "a", "b", "b")]
        result = compare.assignment_summary(documents, [9, 9, 2, 2])
        self.assertEqual(result["adjusted_rand_against_reference_groups"], 1)
        self.assertEqual(result["non_outlier_clusters"], 2)

    def test_outliers_are_counted_individually(self):
        documents = [{"expected_theme": group} for group in ("a", "a", "b", "b")]
        result = compare.assignment_summary(documents, [0, 0, -1, -1])
        self.assertEqual(result["adjusted_rand_against_reference_groups"], 4 / 7)
        self.assertEqual(result["outliers"], 2)
        self.assertEqual(result["reference_group_counts_by_topic"]["-1"], {"b": 2})

    def test_comparison_rejects_changed_text_even_with_the_same_id(self):
        with tempfile.TemporaryDirectory() as directory:
            native, pooled = (Path(directory) / name for name in ("native", "pooled"))
            for run, text in ((native, "original"), (pooled, "changed")):
                run.mkdir()
                (run / "native_output.json").write_text("{}", encoding="utf-8")
                rows = [{"id": "doc-1", "text": text, "expected_theme": "a"}]
                (run / "documents.json").write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same texts"):
                compare.compare_runs(native, pooled)
