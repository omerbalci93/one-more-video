"""Freeze a new blind development sample and score it separately from tuning."""
import argparse
from pathlib import Path

import pandas as pd

from improve_topics import candidates, threshold
from embed_titles import PRIVATE, normalize
from review_topics import sample_pairs, write_page
from validate_topics import verify_order, decisions, metrics


def fresh_pairs(data, first, n=60):
    if not data.period.eq("development").all():
        raise ValueError("Only development starts are allowed.")
    seen = set(pd.concat([first.title, first.previous]).map(normalize))
    pool = data.copy()
    pool["previous"] = pool.groupby("sequence").title.shift()
    pool["previous_topic"] = pool.groupby("sequence").topic.shift()
    pool = pool.loc[pool.previous.notna() & ~pool.session.isin(first.session)]
    pool = pool.loc[~pool.title.map(normalize).isin(seen) & ~pool.previous.map(normalize).isin(seen)]
    if pool.session.nunique() < n:
        raise ValueError("Too few independent sessions for the requested sample.")
    # Give eligible sessions equal weight. Draw one adjacent pair per session.
    return pool.sample(frac=1,random_state=211).drop_duplicates("session").sample(
        n,random_state=212).reset_index(drop=True)


def freeze(path):
    dest = PRIVATE / "confirm_pairs.csv"
    if dest.exists():
        raise FileExistsError("A review is already frozen. Keep its original pair order.")
    d = candidates()
    first = sample_pairs(d)
    verify_order(first,(PRIVATE/"review.html").read_text(encoding="utf-8"))
    training,y = decisions(first,pd.read_csv(path))
    cutoff = threshold(training.prototype_similarity.to_numpy(),y)
    sample = fresh_pairs(d,first)
    sample["original"] = sample.topic.eq(sample.previous_topic)
    sample["similarity"] = sample.prototype_similarity.ge(cutoff)
    sample["cutoff"] = cutoff
    write_page(sample, "confirm.html", "confirmation.csv", confirmation=True)
    sample[["event","original","similarity","hybrid_match","cutoff"]].to_csv(dest,index=False)
    print("Saved",len(sample),"new pairs from",sample.session.nunique(),"sessions.")


def comparison(decided, y):
    """Compare each frozen rule with the original on identical decided pairs."""
    rows = {}
    baseline = decided.original.to_numpy() == y
    for key in ["original", "similarity", "hybrid_match"]:
        pred = decided[key].to_numpy()
        correct = pred == y
        rows[key] = dict(found=(pred & y).sum(), false_matches=(pred & ~y).sum(),
                         gains=(correct & ~baseline).sum(), losses=(~correct & baseline).sum(),
                         accuracy=correct.mean(), **metrics(y, pred))
    return pd.DataFrame(rows).T


def score(path):
    frozen = pd.read_csv(PRIVATE/"confirm_pairs.csv")
    data = candidates()
    data["previous"] = data.groupby("sequence").title.shift()
    sample = frozen.merge(data[["event","previous","title"]],on="event",how="left",validate="one_to_one")
    verify_order(sample,(PRIVATE/"confirm.html").read_text(encoding="utf-8"))
    ratings = pd.read_csv(path)
    if list(ratings.columns) != ["confirmation_pair","rating"]:
        raise ValueError("Use confirmation.csv from the second review.")
    decided,y = decisions(sample,ratings.rename(columns={"confirmation_pair":"pair"}))
    print("Same:", y.sum(), "Different:", (~y).sum(), "Unsure:", len(sample)-len(y))
    print("Always different accuracy:", round((~y).mean(), 3))
    print(comparison(decided,y).round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--freeze",type=Path,help="Path to first ratings")
    group.add_argument("--score",type=Path,help="Path to new ratings")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        score(args.score)
