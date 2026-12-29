"""Evaluate the blind title-pair review using development data only."""
import argparse
from html import escape
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score

from embed_titles import PRIVATE, normalize, study
from prepare_history import ROOT
from review_topics import sample_pairs


def verify_order(pairs, page):
    expected = [escape(s) for row in pairs[["previous", "title"]].values for s in row]
    if re.findall(r"<p>(.*?)</p>", page, re.S) != expected:
        raise ValueError("The saved review page does not match the sampled titles in order.")


def decisions(pairs, ratings):
    r = ratings.sort_values("pair")
    if r.pair.tolist() != list(range(1, len(pairs)+1)) or not r.rating.isin(
            ["same", "different", "unsure"]).all():
        raise ValueError("Expected one valid rating per pair.")
    keep = r.rating.ne("unsure").to_numpy()
    truth = r.rating.eq("same").to_numpy()[keep]
    if len(np.unique(truth)) < 2:
        raise ValueError("Both decided classes are needed for this comparison.")
    return pairs.loc[keep], truth


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[False, True]).ravel()
    return dict(correct=tn+tp, precision=tp/(tp+fp) if tp+fp else np.nan,
                recall=tp/(tp+fn), specificity=tn/(tn+fp),
                f1=2*tp/(2*tp+fp+fn), kappa=cohen_kappa_score(y,pred))


def lookup(names, pairs):
    index = pd.Index(names)
    ids = [index.get_indexer(pairs[col].map(normalize)) for col in ("previous", "title")]
    if any((i < 0).any() for i in ids):
        raise ValueError("A reviewed title is absent from the fitted vocabulary.")
    return ids


def draw(y, pred, path):
    table = confusion_matrix(y, pred, labels=[True,False])
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.set_xlim(0,2)
    ax.set_ylim(2,0)
    for (i,j), n in np.ndenumerate(table):
        color = "#087E80" if i == j else "#AE4724"
        ax.add_patch(plt.Rectangle((j,i),1,1,color=color,ec="white",lw=3))
        ax.text(j+.5,i+.5,f"{n}   ({n/table[i].sum():.0%})",ha="center",va="center",
                color="white",weight="bold",fontsize=15)
    ax.set_xticks([.5,1.5],["Same cluster","Different clusters"])
    ax.xaxis.tick_top()
    ax.set_yticks([.5,1.5],["Rated same","Rated different"])
    ax.tick_params(length=0,pad=9,labelsize=11)
    ax.spines[:].set_visible(False)
    ax.set_title("Do the clusters match the human review?",weight="bold",color="#17324D",pad=17)
    fig.text(.51,-.02,"Percentages within each human rating   /   Unsure pairs excluded",
             ha="center",fontsize=10,color="#17324D")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path,bbox_inches="tight",dpi=150)
    plt.close(fig)


def run(path):
    labels = pd.read_csv(PRIVATE / "assignments.csv")
    data = study().query("period == 'development'").merge(
        labels, on=["event","period"], validate="one_to_one", how="left")
    if data.topic.isna().any():
        raise ValueError("Missing development assignments.")
    pairs = sample_pairs(data)
    verify_order(pairs, (PRIVATE / "review.html").read_text(encoding="utf-8"))
    decided, y = decisions(pairs, pd.read_csv(path))
    pred = decided.answer.eq("same").to_numpy()
    print("Decided, unsure, distinct sessions:", len(y), len(pairs)-len(y), decided.session.nunique())
    print("Always different correct:", (~y).sum())
    rows = {}
    for k in (6,8,10):
        with np.load(PRIVATE / f"candidate_{k}.npz") as f:
            a,b = lookup(f["train_titles"],decided)
            l = f["labels"]
            matches = l[a] == l[b]
            if k == 10 and not np.array_equal(matches,pred):
                raise ValueError("Expected the original ten-cluster assignments.")
            rows[k] = metrics(y,matches)
    print(pd.DataFrame(rows).T.round(4))
    with np.load(PRIVATE / "vectors.npz") as f:
        a,b = lookup(f["titles"],decided)
        v = f["vectors"]
        similarity = (v[a]*v[b]).sum(axis=1)
    print("Exploratory cosine ROC AUC:",roc_auc_score(y,similarity))
    draw(y,pred,ROOT / "figures" / "review.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings",type=Path)
    run(parser.parse_args().ratings)
