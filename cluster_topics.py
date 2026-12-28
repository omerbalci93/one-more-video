"""Compare K-means solutions on distinct development titles, then freeze one."""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from embed_titles import PRIVATE, study

SEEDS = (42, 123, 777)
OPTIONS = (6, 8, 10)


def development_index(events, titles):
    lookup = pd.Index(titles)
    indices = lookup.get_indexer(events.text)
    if (indices < 0).any():
        raise ValueError("Missing embeddings. Run embed_titles.py again.")
    train = np.unique(indices[events.period.eq("development")])
    return train, indices


def distance_margin(distances):
    nearest = np.partition(distances, 1, axis=1)[:, :2]
    return (nearest[:, 1] - nearest[:, 0]) / np.maximum(nearest[:, 1], 1e-12)


def compare(x, k):
    models = [KMeans(n_clusters=k, n_init=4, random_state=s).fit(x) for s in SEEDS]
    stability = np.mean([adjusted_rand_score(a.labels_, b.labels_)
                         for a, b in combinations(models, 2)])
    winner = min(models, key=lambda m: m.inertia_)
    separation = silhouette_score(x, winner.labels_, sample_size=min(len(x), 3000), random_state=42)
    minimum = np.bincount(winner.labels_).min() / len(x)
    return winner, dict(k=k, stability=stability, silhouette=separation, smallest_share=minimum)


def run(choice=None):
    events = study()
    with np.load(PRIVATE / "vectors.npz") as cache:
        titles, vectors = cache["titles"], cache["vectors"]
    train, indices = development_index(events, titles)
    x = vectors[train]
    if choice is None:
        rows = []
        for k in OPTIONS:
            model, stats = compare(x, k)
            rows.append(stats)
            print(stats, flush=True)
            np.savez(PRIVATE / f"candidate_{k}.npz", centers=model.cluster_centers_,
                     train_titles=titles[train], labels=model.labels_)
        pd.DataFrame(rows).to_csv(PRIVATE / "comparison.csv", index=False)
        return
    with np.load(PRIVATE / f"candidate_{choice}.npz") as cache:
        centers = cache["centers"]
        if not np.array_equal(cache["train_titles"], titles[train]):
            raise ValueError("Development titles changed. Refit candidates.")
    from sklearn.metrics.pairwise import euclidean_distances
    distances = euclidean_distances(vectors, centers)
    events["topic"] = distances.argmin(axis=1)[indices]
    events["margin"] = distance_margin(distances)[indices]
    # A low distance margin indicates ambiguity, not a calibrated probability.
    events[["event", "period", "topic", "margin"]].to_csv(PRIVATE / "assignments.csv", index=False)
    np.save(PRIVATE / "centers.npy", centers)
    print(pd.crosstab(events.period, events.topic))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", type=int, choices=OPTIONS)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.select)
