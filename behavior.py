"""Exploratory analysis of provisional cluster sequences on development sessions."""
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from prepare_history import DATABASE


def load_development():
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        events = pd.read_sql("""
            SELECT rowid AS event, session, sequence, end_state, first_observed_channel
            FROM starts WHERE period='development' ORDER BY time
        """, db)
    labels = pd.read_csv(DATABASE.parent / "assignments.csv").query("period == 'development'")
    d = events.merge(labels[["event", "topic"]], how="left", validate="one_to_one")
    if d.topic.isna().any() or len(d) != len(labels):
        raise ValueError("Rebuild topic assignments for the current data.")
    return d


def transitions(d):
    """Each known next state is a cluster or an observed session boundary."""
    following = d.groupby("sequence").topic.shift(-1)
    if not following.notna().equals(d.end_state.eq("next")):
        raise ValueError("Sequence and next-state fields disagree.")
    dest = following.astype("Int64").astype("string")
    dest.loc[d.end_state.eq("session_end")] = "End"
    ids = sorted(d.topic.unique())
    counts = pd.crosstab(d.topic, dest).reindex(
        index=ids, columns=[str(k) for k in ids] + ["End"], fill_value=0)
    return counts, counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)


def streaks(d):
    """One observation per maximal run that reaches two starts."""
    new = d.sequence.ne(d.sequence.shift()) | d.topic.ne(d.topic.shift())
    runs = d.groupby(new.cumsum()).agg(session=("session","first"), topic=("topic","first"),
                                       size=("topic","size"), end=("end_state","last"))
    runs = runs.loc[runs["size"] >= 2].copy()
    runs["extra"] = runs["size"] - 2
    runs["outcome"] = runs.end.map({"next":"switch", "session_end":"end"}).fillna("unknown")
    runs.loc[runs.extra.gt(0), "outcome"] = "stay"
    return runs


def windows(d):
    """Target row plus five earlier cluster IDs from its own sequence."""
    x = d[["session", "topic"]].copy()
    for lag in range(1, 6):
        x[f"lag{lag}"] = d.groupby("sequence").topic.shift(lag)
    return x.dropna().astype(int)


def compare(d):
    # This internal split is exploratory. The clustering used all development titles.
    ids = d.session.unique()
    cut = ids[len(ids) * 4 // 5]
    x = windows(d)
    train, valid = x[x.session < cut], x[x.session >= cut]
    return predict_windows(train, valid), len(train)


def predict_windows(train, valid):
    if train.empty or valid.empty or train.session.max() >= valid.session.min():
        raise ValueError("Require nonempty chronologically separated sessions.")
    scores = valid[["session"]].copy()
    for lag in (0, 1, 5):
        if lag == 0:
            prob = np.tile(train.topic.value_counts(normalize=True).sort_index(), (len(valid), 1))
            classes = np.sort(train.topic.unique())
        else:
            cols = [f"lag{i}" for i in range(1, lag+1)]
            enc = OneHotEncoder(handle_unknown="ignore")
            model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(
                enc.fit_transform(train[cols]), train.topic)
            prob = model.predict_proba(enc.transform(valid[cols]))
            classes = model.classes_
        y = valid.topic.to_numpy()
        if not np.isin(y, classes).all():
            raise ValueError("Validation includes an unseen cluster.")
        scores[f"hit{lag}"] = (classes[prob.argmax(axis=1)] == y).astype(float)
        scores[f"loss{lag}"] = -np.log(prob[np.arange(len(y)), np.searchsorted(classes, y)].clip(1e-15))
    return scores


def bootstrap(session, values, repeats=3000):
    """Percentile interval for a pooled mean, resampling entire sessions."""
    agg = pd.DataFrame({"session":np.asarray(session), "v":np.asarray(values)})
    sums, sizes = agg.groupby("session").v.agg(["sum","size"]).to_numpy().T
    rng = np.random.default_rng(210)
    idx = rng.integers(len(sums), size=(repeats, len(sums)))
    return np.quantile(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1), [.025,.975])
