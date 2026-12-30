"""Prepare a private blind review of randomly sampled development pairs."""
import argparse
from html import escape
from pathlib import Path

import pandas as pd

from embed_titles import PRIVATE, study


def sample_pairs(events, n=60):
    dev = events.loc[events.period.eq("development")].copy()
    dev["previous"] = dev.groupby("sequence").title.shift()
    dev["previous_topic"] = dev.groupby("sequence").topic.shift()
    valid = dev[dev.previous.notna()].sample(n, random_state=210)
    return valid.assign(answer=valid.topic.eq(valid.previous_topic).map({True:"same", False:"different"}))


def write_page(pairs, filename="review.html", download="ratings.csv", confirmation=False):
    cards = []
    for i, row in enumerate(pairs.itertuples(), 1):
        choices = "".join(f'<label><input type="radio" required name="{i}" value="{v}">{v}</label>'
                          for v in ("same", "different", "unsure"))
        cards.append(f"<article><b>Pair {i}</b><p>{escape(row.previous)}</p>"
                     f"<p>{escape(row.title)}</p>{choices}</article>")
    page = """<!doctype html><meta charset="utf-8"><title>Private topic review</title>
    <style>body{font:17px/1.45 system-ui;color:#17324d;max-width:730px;margin:3em auto;background:#eef4f6}
    article{padding:22px;margin:18px 0;background:white;border-radius:12px;overflow-wrap:anywhere}
    b{color:#087e80}label{padding:6px 14px 6px 0;cursor:pointer}button{background:#087e80;
    color:white;padding:15px;border:none;border-radius:8px;font:inherit}header{position:sticky;top:0;
    background:#eef4f6;padding:12px 0;border-bottom:2px solid #087e80}</style>
    <h1>One More Video? · Private review</h1>
    Do these consecutive titles share a broad subject? Ignore the language and creator.
    Choose unsure if a title gives too little information. Keep this page private.
    <header id="progress">No pairs rated yet</header><form>""" + "".join(cards) + """
    <button>Save ratings</button></form><script>
    const form=document.querySelector('form');
    form.onchange=()=>document.querySelector('#progress').textContent=
      [...new FormData(form)].length+' / '+form.querySelectorAll('article').length+' rated';
    form.onsubmit=e=>{e.preventDefault();
      const csv='pair,rating\\n'+[...new FormData(form)].map(x=>x.join(',')).join('\\n');
      const a=document.createElement('a');a.download='ratings.csv';
      a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.click()};
    </script>"""
    if confirmation:
        page = page.replace("Private review", "Second blind review")
        page = page.replace("pair,rating", "confirmation_pair,rating")
    (PRIVATE / filename).write_text(page.replace("'ratings.csv'", repr(download)), encoding="utf-8")


def score(pairs, path):
    ratings = pd.read_csv(path).set_index("pair").sort_index()
    if list(ratings.index) != list(range(1, len(pairs)+1)) or not ratings.rating.isin(
            ["same", "different", "unsure"]).all():
        raise ValueError("Expected one rating for every pair.")
    predicted = pairs.answer.to_numpy()
    keep = ratings.rating.ne("unsure")
    print(pd.crosstab(ratings.rating, predicted))
    if keep.any():
        print("Agreement on decided pairs:", ratings.rating[keep].eq(predicted[keep]).mean())
        print("Always-different baseline:", ratings.rating[keep].eq("different").mean())
    else:
        print("No decided pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    labels = pd.read_csv(PRIVATE / "assignments.csv")
    data = study().merge(labels, on=["event","period"], validate="one_to_one", how="left")
    if data.topic.isna().any():
        raise ValueError("Missing assignments. Rebuild topics.")
    pairs = sample_pairs(data)
    if args.ratings:
        score(pairs, args.ratings)
    else:
        write_page(pairs)
