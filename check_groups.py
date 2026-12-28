"""Development-only keyword diagnostic. These are weak labels, not ground truth."""
import re
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from embed_titles import PRIVATE

KEYWORDS = {
    "basketball": "nba|basketball|basketbol|lakers",
    "football": "futbol|football|soccer|ronaldo|messi|fifa",
    "chess": "chess|satranç|satranc|carlsen",
    "video games": "valorant|csgo|minecraft|pubg|leagueoflegends|gta",
    "fitness": "fitness|workout|gym|bodybuilding",
    "programming": "python|javascript|coding|programlama",
}


def check(k):
    with np.load(PRIVATE / f"candidate_{k}.npz") as f:
        text = pd.Series(f["train_titles"])
        labels = f["labels"]
    hits = pd.DataFrame({name: text.str.contains(r"\b(?:" + words + r")\b", flags=re.I)
                         for name, words in KEYWORDS.items()})
    single = hits.sum(axis=1).eq(1)
    reference = hits.loc[single].idxmax(axis=1)
    tab = pd.crosstab(reference, labels[single])
    print(k, "clusters,", len(reference), "keyword hits, adjusted Rand index",
          round(adjusted_rand_score(reference, labels[single]), 3))
    print(tab)


if __name__ == "__main__":
    for k in (6, 8, 10):
        check(k)
