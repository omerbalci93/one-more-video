import unittest

import numpy as np
import pandas as pd

from behavior import predict_windows
from evaluate import regroup, score
from prepare_history import parse


class HeldOutTests(unittest.TestCase):
    def test_training_mode_is_used_even_if_test_mode_differs(self):
        data = pd.DataFrame({"session":[1]*10+[2]*10, "sequence":[1]*10+[2]*10,
                             "period":["development"]*10+["evaluation"]*10,
                             "topic":[0]*9+[1]+[1]*9+[0]})
        result = score(data)
        self.assertEqual(len(result),5)
        self.assertEqual(result.hit0.sum(),1)
        np.testing.assert_allclose(result.loss0,-np.log([.2,.2,.2,.2,.8]))

    def test_shared_session_rejected(self):
        data = pd.DataFrame({"session":[1]})
        with self.assertRaises(ValueError):
            predict_windows(data,data)

    def test_longer_gap_discards_straddling_session(self):
        times = ["00:00","02:00","02:50","05:00"]
        raw = parse([dict(time=f"2025-01-01T{t}:00Z",title="Watched Example",
                          titleUrl="https://youtube.com/watch?v=test") for t in times])
        d = pd.DataFrame(dict(time=raw.time.dt.tz_convert("UTC"), topic=0,
                              period=["development"]*2+["evaluation"]*2))
        self.assertEqual(len(regroup(raw,d,45)),4)
        self.assertEqual(regroup(raw,d,60).index.tolist(),[0,3])
