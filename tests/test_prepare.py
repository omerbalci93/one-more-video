import unittest
from prepare_history import parse, engineer


def row(minute, **extra):
    return dict(time=f"2025-04-04T21:{minute:02}:00Z", title="Watched Example",
                titleUrl="https://www.youtube.com/watch?v=example",
                subtitles=[{"url": "https://www.youtube.com/channel/example"}]) | extra


class PreparationTests(unittest.TestCase):
    def test_ad_breaks_sequence_but_not_session(self):
        x, _ = engineer(parse([row(3), row(1), row(2, details=[{"name": "From Google Ads"}])]))
        self.assertEqual(x.prior_starts.tolist(), [0, 0])
        self.assertEqual(x.session_position.tolist(), [1, 2])
        self.assertEqual(x.end_state.tolist(), ["interrupted", "open"])
        self.assertTrue(x.gap_seconds.isna().all())
        self.assertEqual(x.first_observed_channel.tolist(), [True, False])

    def test_clock_replays_and_gap(self):
        x, _ = engineer(parse([row(0), row(5), row(50)]))
        self.assertEqual(x.date.iloc[0], "2025-04-05")
        self.assertTrue(x.weekend.all())
        self.assertEqual(x.hour.tolist(), [0, 0, 0])
        self.assertEqual(x.end_state.tolist(), ["next", "session_end", "open"])
        self.assertEqual(x.gap_seconds.iloc[1], 300)
        self.assertTrue(x.same_channel.iloc[1])
        self.assertTrue(x.same_channel.isna().iloc[2])

    def test_ties_and_unknowns(self):
        x, _ = engineer(parse([row(1), row(2), row(2), row(3, title=None), row(4)]))
        self.assertEqual(x.prior_starts.tolist(), [0, 0])
        self.assertEqual(x.title.tolist(), ["Example", "Example"])

    def test_whole_session_split(self):
        x, _ = engineer(parse([row(i) for i in range(50)]), 1)
        self.assertEqual(x.period.value_counts().to_dict(), {"development": 40, "evaluation": 10})
        x, _ = engineer(parse([row(i) for i in range(7)]))
        self.assertEqual(x.prior_starts.ge(5).sum(), 2)
        self.assertEqual(x.period.nunique(), 1)

    def test_invalid_time(self):
        with self.assertRaises(ValueError):
            parse([row(0, time=None)])
