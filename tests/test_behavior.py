import unittest
import numpy as np
import pandas as pd
from behavior import streaks, transitions, windows, bootstrap


def fixture():
    return pd.DataFrame({
        "session": [1]*6 + [2]*5,
        "sequence": [1]*6 + [2]*3 + [3]*2,
        "topic": [0,0,0,0,1,1, 1,1,1, 1,1],
        "end_state": ["next"]*5 + ["session_end","next","next","interrupted","next","open"]
    })


class BehaviorTests(unittest.TestCase):
    def test_each_run_counted_once(self):
        r = streaks(fixture())
        self.assertEqual(r.extra.tolist(), [2,0,1,0])
        self.assertEqual(r.outcome.tolist(), ["stay","end","stay","unknown"])
        self.assertEqual(r.end.tolist(), ["next","session_end","interrupted","open"])

    def test_switch_after_pair(self):
        x = fixture()
        x.loc[2:3,"topic"] = 1
        self.assertEqual(streaks(x).outcome.iloc[0], "switch")

    def test_known_outcomes(self):
        counts, p = transitions(fixture())
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertEqual(counts.loc[0,"1"],1)
        self.assertEqual(counts.loc[1,"End"],1)
        self.assertEqual(counts.to_numpy().sum(),9)

    def test_only_past_features(self):
        row = windows(fixture())
        self.assertEqual(len(row),1)
        self.assertEqual(row.iloc[0].tolist(),[1,1,1,0,0,0,0])

    def test_bootstrap_preserves_pairs(self):
        np.testing.assert_allclose(bootstrap([1,1,2,2],[1,-1,0,0]),[0,0])
