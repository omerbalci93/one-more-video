"""Consistency checks for the public, privacy-preserving results package."""
import json
import unittest
from pathlib import Path

import nbformat
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class PublicResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((ROOT / "model_summary.json").read_text(encoding="utf-8"))

    def test_paired_counts_and_interval(self):
        d = self.data
        main = d["checks"]["45 min"]
        diff = d["models"]["Last five"]["correct"] - d["models"]["Last one"]["correct"]
        self.assertEqual(diff, d["five_only"] - d["one_only"])
        self.assertAlmostEqual(main["diff"], 100 * diff / d["test_targets"], places=5)
        self.assertLessEqual(main["low"], main["diff"])
        self.assertGreaterEqual(main["high"], main["diff"])
        self.assertEqual(d["models"]["Frequency"]["correct"], d["test_mode_count"])

    def test_length_groups_partition_the_test_set(self):
        groups = [self.data["checks"][k] for k in ("6-20","21-50","51+")]
        self.assertEqual(sum(row["units"] for row in groups),self.data["test_targets"])
        self.assertEqual(sum(row["sessions"] for row in groups),self.data["contributing_sessions"])

    def test_streak_denominators(self):
        reached = self.data["streak_counts"]
        counts = self.data["outcomes"]
        self.assertTrue(np.all(np.diff(reached) <= 0))
        self.assertEqual(reached[0]-reached[1], counts["switch"]+counts["end"])
        self.assertLessEqual(reached[1], counts["stay"])

    def test_notebooks_are_saved_without_errors(self):
        for name in ("01_eda.ipynb", "02_modeling.ipynb"):
            book = nbformat.read(ROOT / name, as_version=4)
            nbformat.validate(book)
            cells = [c for c in book.cells if c.cell_type=="code"]
            self.assertTrue(cells)
            for cell in cells:
                self.assertIsNotNone(cell.execution_count)
                for output in cell.outputs:
                    self.assertNotEqual(output.output_type,"error")
                    self.assertNotEqual(output.get("name"),"stderr")
