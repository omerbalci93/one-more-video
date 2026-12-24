"""Create a private SQLite database from an English YouTube Takeout export."""
import argparse
import sqlite3
from datetime import timedelta, timezone
from pathlib import Path

import pandas as pd

from audit_history import has_title, is_ad, load_history, video_id

LOCAL = timezone(timedelta(hours=3))
ROOT = Path(__file__).resolve().parent
DATABASE = ROOT.parent / "private" / "youtube.sqlite"


def parse(records):
    events = []
    for item in records:
        r = item if isinstance(item, dict) else {}
        key = video_id(r.get("titleUrl"))
        if is_ad(r):
            status = "ad"
        elif not key:
            status = "unsupported"
        elif not has_title(r):
            status = "missing_title"
        else:
            status = "usable"
        links = r.get("subtitles") or []
        channel = next((s["url"] for s in links if isinstance(s, dict)
                        and isinstance(s.get("url"), str)
                        and ("youtube.com/channel/" in s["url"] or "youtube.com/@" in s["url"])), None)
        title = r["title"].removeprefix("Watched ").strip() if status == "usable" else None
        events.append((r.get("time"), status, key, title, channel))
    df = pd.DataFrame(events, columns=["time", "status", "video_id", "title", "channel"])
    df["time"] = pd.to_datetime(df.time, utc=True, format="ISO8601", errors="coerce").dt.tz_convert(LOCAL)
    if df.time.isna().any() or df.empty:
        raise ValueError("Empty input or unplaceable timestamps. Review the export before sequencing.")
    df = df.sort_values("time", kind="stable", ignore_index=True)
    tied = df.time.duplicated(keep=False)
    df.loc[tied & df.status.eq("usable"), "status"] = "tied"
    df["study"] = df.time.dt.year >= 2023
    return df


def engineer(events, gap=45):
    """Group on all timestamps, then split usable sequences at excluded rows."""
    if gap <= 0:
        raise ValueError("Gap must be positive.")
    df = events.copy()
    valid = df.status.eq("usable")
    boundary = df.time.diff().ge(pd.Timedelta(minutes=gap)) | df.study.ne(df.study.shift())
    df["session"] = boundary.cumsum()
    df["sequence"] = (boundary | ~valid).cumsum()
    ids = df.loc[df.study, "session"].unique()
    split = len(ids) * 4 // 5
    df["period"] = "archive"
    df.loc[df.study, "period"] = "development"
    df.loc[df.session.isin(ids[split:]), "period"] = "evaluation"
    clean = df.loc[valid].copy()
    clean["date"] = clean.time.dt.strftime("%Y-%m-%d")
    clean["month"] = clean.time.dt.strftime("%Y-%m")
    clean["hour"] = clean.time.dt.hour
    clean["weekday"] = clean.time.dt.dayofweek
    clean["weekend"] = clean.weekday.ge(5)
    clean["session_position"] = clean.groupby("session").cumcount() + 1
    seq = clean.groupby("sequence")
    clean["prior_starts"] = seq.cumcount()
    clean["gap_seconds"] = seq.time.diff().dt.total_seconds()
    clean["first_observed_channel"] = (
        ~clean.duplicated(["study", "channel"]) & clean.channel.notna())
    clean["same_channel"] = clean.channel.astype("string").eq(seq.channel.shift().astype("string"))
    clean["end_state"] = "next"
    clean.loc[~valid.shift(-1, fill_value=False).loc[valid], "end_state"] = "interrupted"
    clean.loc[boundary.shift(-1, fill_value=False).loc[valid], "end_state"] = "session_end"
    if valid.iloc[-1]:
        clean.loc[valid.index[-1], "end_state"] = "open"
    summary = df.groupby(["period", "session", "status"]).size().unstack(fill_value=0)
    return clean.drop(columns="status"), summary.reset_index()


def save(records, destination=DATABASE):
    dest = destination.resolve()
    if dest.is_relative_to(ROOT):
        raise ValueError("Keep the database outside the repository.")
    events = parse(records)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(dest) as db:
        for gap in (30, 45, 60):
            clean, sessions = engineer(events, gap)
            if gap == 45:
                clean.to_sql("starts", db, index=False, if_exists="replace")
            sessions["windows"] = sessions.session.map(
                clean.prior_starts.ge(5).groupby(clean.session).sum()).fillna(0).astype(int)
            sessions.to_sql(f"sessions_{gap}", db, index=False, if_exists="replace")
    print(f"Saved {len(clean):,} usable starts from {len(events):,} records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    save(load_history(args.history))
