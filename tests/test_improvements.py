import unittest
import numpy as np
import pandas as pd
from improve_topics import history_blend, crossfit, threshold
from confirm_topics import fresh_pairs


class Improvements(unittest.TestCase):
    def test_channel_context_is_strictly_historical(self):
        x = np.array([[1.,0.],[0.,1.],[0.,1.],[1.,0.]])
        z = history_blend(x,["a","b","a",None])
        np.testing.assert_allclose(z[:2],x[:2])
        self.assertGreater(z[2,0],0)
        np.testing.assert_allclose(z[3],x[3])
        np.testing.assert_allclose(z[:3],history_blend(x[:3],["a","b","a"]))

    def test_threshold_and_grouped_prediction(self):
        x = np.tile([.1,.9],10)
        y = x>.5
        self.assertAlmostEqual(threshold(x,y),.5)
        np.testing.assert_array_equal(crossfit(x,y,np.repeat(np.arange(10),2)),y)

    def test_fresh_pairs_exclude_reviewed_sessions_and_titles(self):
        d = pd.DataFrame(dict(title=list("abcdefghi"),sequence=[1,1,2,2,3,3,4,4,4],
                              topic=1,session=[1,1,2,2,3,3,4,4,4],period="development"))
        first = pd.DataFrame(dict(session=[1],title=["d"],previous=["b"]))
        p = fresh_pairs(d,first,2)
        self.assertEqual(set(p.session),{3,4})
        self.assertTrue(p.previous.notna().all())
        d.loc[8,"period"]="evaluation"
        with self.assertRaises(ValueError):
            fresh_pairs(d,first,2)
