"""All watch events are fictional. No personal history is needed for testing."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from audit_history import audit, load_history


def watch(minute, key="sample"):
    return {
        "time": f"2026-01-01T00:{minute:02}:00Z",
        "title": "Watched An imaginary video",
        "titleUrl": f"https://www.youtube.com/watch?v={key}",
    }


class AuditTests(unittest.TestCase):
    def test_zip_reads_only_watch_history(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "archive.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr("Takeout/history/search-history.json", "unrelated")
                archive.writestr("Takeout/history/watch-history.json", json.dumps([watch(1)]))
            report = audit(load_history(path))
            self.assertEqual(report["candidate_starts"], 1)
            self.assertNotIn("imaginary", json.dumps(report))
            self.assertNotIn("sample", json.dumps(report))
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_plain_json_and_unsupported_input(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "history.json"
            path.write_text(json.dumps([watch(0)]), encoding="utf-8")
            self.assertEqual(load_history(path), [watch(0)])
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_history(path)
            with self.assertRaises(ValueError):
                audit([{"title": "Searched for something"}])

    def test_exact_gap_starts_new_session(self):
        records = [watch(45), watch(0)]
        self.assertEqual(audit(records)["sessions"], 2)
        self.assertEqual(audit(records)["one_video_windows"], 0)
        self.assertEqual(audit(records, 60)["sessions"], 1)
        self.assertEqual(audit([watch(0), watch(44)])["sessions"], 1)

    def test_unsorted_replays_and_prediction_windows(self):
        result = audit([watch(i) for i in reversed(range(7))])
        self.assertEqual(result["immediate_replays"], 6)
        self.assertEqual(result["one_video_windows"], 6)
        self.assertEqual(result["five_video_windows"], 2)
        self.assertEqual(result["sessions_with_3_in_a_row"], 1)

    def test_missing_link_or_title_breaks_adjacency(self):
        for replacement in ({"titleUrl": None}, {"title": None},
                            {"title": "Watched https://www.youtube.com/watch?v=sample"}):
            result = audit([watch(0), watch(1) | replacement, watch(2)])
            self.assertEqual(result["candidate_starts"], 2)
            self.assertEqual(result["one_video_windows"], 0)

    def test_ties_across_time_zones_and_invalid_times(self):
        other = watch(2) | {"time": "2026-01-01T03:01:00+03:00"}
        result = audit([watch(0), watch(1), other, watch(3), {}, None])
        self.assertEqual(result["tied_records"], 2)
        self.assertEqual(result["invalid_time"], 2)
        self.assertEqual(result["one_video_windows"], 0)

    def test_channel_coverage_excludes_unusable_starts(self):
        channel = {"subtitles": [{"url": "https://www.youtube.com/channel/fictional"}]}
        result = audit([watch(0) | channel, watch(1) | channel | {"title": None},
                        watch(2) | {"subtitles": None}])
        self.assertEqual(result["candidates_with_channel_link"], 1)
        self.assertNotIn("fictional", json.dumps(result))

    def test_prediction_windows_are_grouped_by_session_even_across_breaks(self):
        first = [watch(i) for i in range(14)]
        first[6]["title"] = None
        second = [watch(i) for i in range(20, 26)]
        result = audit(first + second, gap_minutes=5)
        self.assertEqual(result["sessions_with_3_in_a_row"], 2)
        self.assertEqual(result["five_video_windows"], 4)
        self.assertEqual(result["sessions_with_five_video_windows"], 2)
        self.assertEqual(result["max_five_video_windows_per_session"], 3)

    def test_ads_are_not_predictions_and_break_adjacency(self):
        ad = watch(1) | {"details": [{"name": "From Google Ads"}]}
        regular = watch(2) | {"title": "Watched How Google Ads works", "details": None}
        report = audit([watch(0), ad, regular])
        self.assertEqual(report["marked_ads"], 1)
        self.assertEqual(report["candidate_starts"], 2)
        self.assertEqual(report["one_video_windows"], 0)
        self.assertEqual(audit([ad])["candidate_starts"], 0)

    def test_empty_export(self):
        report = audit([])
        self.assertEqual(report["sessions"], 0)
        self.assertIsNone(report["first_month_utc"])
