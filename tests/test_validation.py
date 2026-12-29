import unittest
import numpy as np
import pandas as pd
from validate_topics import decisions, metrics, verify_order


class ValidationTests(unittest.TestCase):
    def test_align_and_drop_unsure(self):
        pairs = pd.DataFrame({"answer": ["same", "different", "different"]})
        votes = pd.DataFrame({"pair": [3,1,2], "rating": ["same","different","unsure"]})
        chosen, truth = decisions(pairs, votes)
        self.assertEqual(chosen.index.tolist(), [0,2])
        self.assertEqual(truth.tolist(), [False,True])
        votes["pair"] = [1,1,2]
        with self.assertRaises(ValueError):
            decisions(pairs, votes)

    def test_page_identity(self):
        pairs = pd.DataFrame({"previous":["A & B"], "title":["C"]})
        verify_order(pairs, "<p>A &amp; B</p><p>C</p>")
        with self.assertRaises(ValueError):
            verify_order(pairs, "<p>C</p><p>A &amp; B</p>")

    def test_same_is_positive(self):
        result = metrics(np.array([1,1,1,0,0]), np.array([1,0,0,1,0]))
        self.assertEqual(result["correct"],2)
        self.assertAlmostEqual(result["recall"],1/3)
        self.assertAlmostEqual(result["precision"],.5)
