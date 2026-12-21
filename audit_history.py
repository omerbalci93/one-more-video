"""Read one YouTube Takeout watch history locally and print aggregate counts."""

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zipfile import BadZipFile, ZipFile, is_zipfile


def load_history(path):
    """Read only watch-history.json from a ZIP, without extracting the archive."""
    if is_zipfile(path):
        with ZipFile(path) as archive:
            matches = [
                item for item in archive.infolist()
                if Path(item.filename).name.casefold() == "watch-history.json"
            ]
            if len(matches) != 1:
                raise ValueError("Expected one watch-history.json in the ZIP. "
                                 "For a localized filename, supply the watch JSON directly.")
            with archive.open(matches[0]) as stream:
                records = json.load(stream)
    else:
        if path.suffix.lower() != ".json":
            raise ValueError("Supply a watch history JSON file or a Takeout ZIP.")
        with path.open("rb") as stream:
            records = json.load(stream)
    if not isinstance(records, list):
        raise ValueError("Expected a JSON list of watch records.")
    return records


def video_id(url):
    """Recognize YouTube video links without opening them."""
    if not isinstance(url, str):
        return None
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        return None
    if parts.path == "/watch":
        return parse_qs(parts.query).get("v", [None])[0]
    if parts.path.startswith(("/shorts/", "/live/")):
        return parts.path.split("/")[2] or None
    return None


def is_ad(record):
    """Use explicit Takeout metadata, never title keywords, to identify ads."""
    details = record.get("details")
    return isinstance(details, list) and any(
        isinstance(detail, dict) and detail.get("name") == "From Google Ads"
        for detail in details
    )


def has_title(record):
    title = record.get("title")
    if not isinstance(title, str):
        return False
    text = title.removeprefix("Watched ").strip()
    return bool(text and text != "Watched" and text != record.get("titleUrl")
                and not re.search(r"https?://(?:www\.)?youtube\.com/", text, re.I))


def has_channel_link(record):
    subtitles = record.get("subtitles")
    return isinstance(subtitles, list) and any(
        isinstance(item, dict) and isinstance(item.get("url"), str)
        and re.match(r"https?://(?:www\.)?youtube\.com/(?:channel/|@)\S+", item["url"])
        for item in subtitles
    )


def audit(records, gap_minutes=45):
    """Count potential prediction windows before topic assignment."""
    if gap_minutes <= 0:
        raise ValueError("The session gap must be positive.")
    counts = dict.fromkeys((
        "invalid_time", "marked_ads", "unrecognized_video_link", "missing_or_url_title",
        "candidate_starts", "candidates_with_channel_link", "tied_records",
        "sessions", "sessions_with_3_in_a_row",
        "one_video_windows", "five_video_windows", "immediate_replays",
        "sessions_with_five_video_windows", "max_five_video_windows_per_session",
    ), 0)
    events = []
    for row in records:
        if not isinstance(row, dict):
            row = {}
        try:
            instant = datetime.fromisoformat(row.get("time"))
            if instant.tzinfo is None:
                raise ValueError
            instant = instant.astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            counts["invalid_time"] += 1
            continue
        key = video_id(row.get("titleUrl"))
        if is_ad(row):
            counts["marked_ads"] += 1
            key = None
        elif not key:
            counts["unrecognized_video_link"] += 1
        elif not has_title(row):
            counts["missing_or_url_title"] += 1
            key = None
        else:
            counts["candidate_starts"] += 1
            counts["candidates_with_channel_link"] += int(has_channel_link(row))
        events.append((instant, key))

    if records and not counts["candidate_starts"] and not counts["marked_ads"]:
        raise ValueError("No usable video starts. Check the input format and watch history fields.")

    events.sort(key=lambda event: event[0])
    frequencies = Counter(instant for instant, _ in events)
    previous_time = previous_id = None
    run = session_windows = 0
    gap = timedelta(minutes=gap_minutes)
    for instant, key in events:
        if previous_time is None or instant - previous_time >= gap:
            counts["sessions"] += 1
            previous_id = None
            run = session_windows = 0
            reached_three = False
        # Do not construct a transition across an ambiguous or unknown record.
        if frequencies[instant] > 1:
            counts["tied_records"] += 1
            key = None
        run = run + 1 if key else 0
        if run == 3 and not reached_three:
            counts["sessions_with_3_in_a_row"] += 1
            reached_three = True
        counts["one_video_windows"] += int(run >= 2)
        if run >= 6:
            counts["sessions_with_five_video_windows"] += int(session_windows == 0)
            session_windows += 1
            counts["five_video_windows"] += 1
            counts["max_five_video_windows_per_session"] = max(
                counts["max_five_video_windows_per_session"], session_windows
            )
        counts["immediate_replays"] += int(key is not None and key == previous_id)
        previous_time, previous_id = instant, key
    return {
        "records": len(records),
        "gap_minutes": gap_minutes,
        "first_month_utc": events[0][0].strftime("%Y-%m") if events else None,
        "last_month_utc": events[-1][0].strftime("%Y-%m") if events else None,
        **counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, help="Private watch JSON or Takeout ZIP")
    parser.add_argument("--gap", type=int, default=45, help="Session gap in minutes")
    args = parser.parse_args()
    try:
        report = audit(load_history(args.history), args.gap)
    except (OSError, UnicodeError, json.JSONDecodeError, BadZipFile, RuntimeError):
        parser.error("Cannot read this file. Check permissions, ZIP integrity and JSON format.")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
