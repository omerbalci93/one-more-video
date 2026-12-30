"""Compare topic definitions using the first review. Never fit on evaluation sessions."""
import argparse
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from embed_titles import normalize, PRIVATE
from prepare_history import DATABASE
from review_topics import sample_pairs
from topic_prompts import PROMPTS
from validate_topics import decisions, metrics, verify_order


def history_blend(vectors, channels):
    """Add up to one third channel context, using only strictly earlier starts."""
    sums = {}
    counts = defaultdict(int)
    result = vectors.copy()
    for i, (v, channel) in enumerate(zip(vectors, channels, strict=True)):
        if pd.isna(channel):
            continue
        n = counts[channel]
        if n:
            weight = n / (3 * (n + 3))
            result[i] = (1-weight)*v + weight*sums[channel]/n
        else:
            sums[channel] = np.zeros_like(v)
        sums[channel] += v
        counts[channel] += 1
    return result / np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1e-12)


def threshold(x, y):
    # Equal weight for recall and specificity. Midpoints avoid ties at sample values.
    distinct = np.unique(x)
    grid = np.r_[-1., (distinct[1:]+distinct[:-1])/2, 1.01]
    match = x[:,None] >= grid
    objective = match[y].mean(axis=0) - match[~y].mean(axis=0)
    best = np.flatnonzero(np.isclose(objective,objective.max()))
    return grid[best[len(best)//2]]


def crossfit(x, truth, sessions):
    pred = np.zeros(len(x),dtype=bool)
    for fit, check in GroupKFold(n_splits=5).split(x,truth,sessions):
        pred[check] = x[check] >= threshold(x[fit],truth[fit])
    return pred


def candidates():
    with closing(sqlite3.connect(DATABASE.as_uri()+"?mode=ro",uri=True)) as db:
        d = pd.read_sql("""SELECT rowid AS event, title, channel, session, sequence, period
                          FROM starts WHERE period='development' ORDER BY time""",db)
    original = pd.read_csv(PRIVATE/"assignments.csv")
    d = d.merge(original[["event","topic","period"]],on=["event","period"],how="left",validate="one_to_one")
    if d.topic.isna().any():
        raise ValueError("Missing development labels.")
    with np.load(PRIVATE/"vectors.npz") as f:
        ids = pd.Index(f["titles"]).get_indexer(d.title.map(normalize))
        if (ids < 0).any():
            raise ValueError("Missing embeddings.")
        v = f["vectors"][ids]
    with np.load(PRIVATE/"prototypes.npz") as f:
        if f["prompts"].tolist() != [s for texts in PROMPTS.values() for s in texts]:
            raise ValueError("Regenerate prompt vectors.")
        centers = f["centers"]
    blended = history_blend(v,d.channel)
    for name, vectors in [("prototype",v),("hybrid",blended)]:
        logits = vectors @ centers.T
        d[name] = np.array(list(PROMPTS))[logits.argmax(axis=1)]
        d[name+"_similarity"] = np.einsum("ij,ij->i",vectors,np.roll(vectors,1,axis=0))
        d.loc[d.sequence.ne(d.sequence.shift()),name+"_similarity"] = np.nan
        d[name+"_match"] = d[name].eq(d.groupby("sequence")[name].shift())
    return d


def evaluate(d,ratings):
    pairs = sample_pairs(d)
    verify_order(pairs,(PRIVATE/"review.html").read_text(encoding="utf-8"))
    decided,y = decisions(pairs,ratings)
    old = decided.answer.eq("same").to_numpy()
    methods = {"K-means":old}
    for name in ["prototype","hybrid"]:
        methods[name] = decided[name+"_match"].to_numpy()
        values = decided[name+"_similarity"].to_numpy()
        methods[name+" cosine"] = crossfit(values,y,decided.session.to_numpy())
        print(name, "threshold for future review",threshold(values,y))
    rows = {}
    for name,pred in methods.items():
        rows[name] = dict(tp=sum(y & pred),fp=sum(~y & pred),
                          recovered=sum(y & pred & ~old),lost=sum(y & old & ~pred),
                          **metrics(y,pred))
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings",type=Path)
    args = parser.parse_args()
    events = candidates()
    scores = evaluate(events,pd.read_csv(args.ratings))
    print(scores.round(3).to_string())
    print(events[["prototype_match","hybrid_match"]].loc[events.prototype_similarity.notna()].mean())
    events[["event","prototype_match","hybrid_match","prototype","hybrid","prototype_similarity","hybrid_similarity"]].to_csv(
        PRIVATE/"topic_experiment.csv",index=False)
    scores.to_csv(PRIVATE/"topic_scores.csv")
