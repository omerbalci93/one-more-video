"""Run the locked comparison. All printed results are aggregate."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from audit_history import load_history
from behavior import bootstrap, predict_windows, streaks, windows
from prepare_history import DATABASE, engineer, parse


def load():
    with closing(sqlite3.connect(DATABASE.as_uri()+"?mode=ro", uri=True)) as db:
        d = pd.read_sql("""SELECT rowid AS event, time, period, session, sequence, end_state,
                           first_observed_channel FROM starts WHERE study=1 ORDER BY time""", db)
    labels = pd.read_csv(DATABASE.parent/"assignments.csv")
    d = d.merge(labels[["event","period","topic"]], on=["event","period"],
                how="left", validate="one_to_one")
    if len(d) != len(labels) or d.topic.isna().any() or d.topic.nunique() != 10:
        raise ValueError("Expected complete ten-cluster assignments.")
    d["time"] = pd.to_datetime(d.time, utc=True, format="ISO8601")
    return d


def regroup(events, d, gap, omit_ads=False):
    raw = events.loc[~events.status.eq("ad")] if omit_ads else events
    clean, _ = engineer(raw, gap)
    fresh = clean.loc[clean.study, ["time","session","sequence"]].reset_index(drop=True)
    if not fresh.time.dt.tz_convert("UTC").equals(d.time):
        raise ValueError("Takeout starts do not match the original database.")
    fresh["period"] = d.period
    fresh["topic"] = d.topic
    crosses = fresh.groupby("session").period.transform("nunique").gt(1)
    return fresh.loc[~crosses]


def score(d):
    dev = d.loc[d.period.eq("development")]
    test = d.loc[d.period.eq("evaluation")]
    train = windows(dev)
    result = predict_windows(train, windows(test))
    result["length"] = result.session.map(test.session.value_counts())
    return result


def summary(s):
    diff = s.hit5 - s.hit1
    low, high = bootstrap(s.session, diff)
    return [len(s), s.session.nunique(), 100*s.hit1.mean(), 100*s.hit5.mean(),
            100*diff.mean(), 100*low, 100*high]


def evaluate(d, events=None):
    s = score(d)
    per_session = s.groupby("session", as_index=False).mean()
    print("Correct predictions", s[["hit0","hit1","hit5"]].sum().tolist())
    print("Pooled means", s.drop(columns=["session","length"]).mean().round(6))
    print("Equal session weights", per_session.drop(columns=["session","length"]).mean().round(6))
    print("Loss difference interval", bootstrap(s.session, s.loss5-s.loss1))
    rows = {"45 min":summary(s), "Equal sessions":summary(per_session)}
    largest = s.session.value_counts().idxmax()
    rows["Drop largest"] = summary(s[s.session != largest])
    for name, group in s.groupby(pd.cut(s.length,[5,20,50,np.inf],
                                        labels=["6-20","21-50","51+"]), observed=True):
        rows[name] = summary(group)
    if events is not None:
        for name, gap, omit in [("30 min",30,False),("60 min",60,False),("Omit ads",45,True)]:
            rows[name] = summary(score(regroup(events,d,gap,omit)))
    report = pd.DataFrame.from_dict(rows, orient="index",
        columns=["units","sessions","one","five","diff","low","high"])
    print(report.round(3).to_string())
    test = d[d.period.eq("evaluation")]
    r = streaks(test)
    known = r[r.outcome.ne("unknown")]
    print("Streaks",r.outcome.value_counts().to_dict())
    print("Stay interval",bootstrap(known.session,known.outcome.eq("stay")))
    full = r[r.end.isin(["next","session_end"])]
    print("Streaks reaching 2 through 6 starts", [int(full.extra.ge(i).sum()) for i in range(5)])
    same = test.topic.eq(test.groupby("sequence").topic.shift())
    print("First observed channel on repeat",int(test.loc[same,"first_observed_channel"].sum()),int(same.sum()))
    return report, s


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="Original Takeout for gap and ad checks")
    args = parser.parse_args()
    events = parse(load_history(args.history)) if args.history else None
    evaluate(load(),events)
