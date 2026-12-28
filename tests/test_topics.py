import unittest
import numpy as np
import pandas as pd

from cluster_topics import development_index, distance_margin, compare
from embed_titles import normalize
from review_topics import sample_pairs


class TopicTests(unittest.TestCase):
    def test_remove_only_generic_hashtags(self):
        self.assertEqual(normalize(" Öğrenci   #Shorts #python "), "Öğrenci #python")
        self.assertEqual(normalize("#shorts"), "#shorts")

    def test_only_distinct_development_titles_fit(self):
        df = pd.DataFrame(dict(text=["a","a","c","b","c"],
                               period=["development"]*3+["evaluation"]*2))
        train, mapping = development_index(df, ["a","b","c"])
        self.assertEqual(train.tolist(), [0,2])
        self.assertEqual(mapping.tolist(), [0,0,2,1,2])
        with self.assertRaises(ValueError):
            development_index(df, ["a","b"])

    def test_margin_handles_ties(self):
        np.testing.assert_allclose(distance_margin(np.array([[1.,1.,3.],[4.,2.,3.]])), [0,1/3])

    def test_pair_review_respects_breaks(self):
        df = pd.DataFrame(dict(sequence=[1,2,2,3,3],title=list("abcde"),
                               topic=[0,1,1,1,0],period=["development"]*3+["evaluation"]*2))
        pair = sample_pairs(df,1).iloc[0]
        self.assertEqual((pair.previous,pair.title,pair.answer), ("b","c","same"))

    def test_separated_blobs(self):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            _, stats = compare(np.array([[0.],[.1],[10.],[10.1]]), 2)
        self.assertAlmostEqual(stats["stability"], 1)
        self.assertGreater(stats["silhouette"], .95)
