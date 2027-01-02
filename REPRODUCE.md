# How to explore and reproduce the project

## For reviewers

Read the [main finding](README.md#did-five-clues-beat-one), [full results](results.md) or the rendered notebooks directly on GitHub. No sign-in to a Google account, model download or access to personal records is needed.

| Entry point | What you can check | Inputs |
| --- | --- | --- |
| [01 · Exploratory analysis](01_eda.ipynb) | Coverage, session sizes, channel changes and time of day | Saved outputs are public. Rerunning requires the private database. |
| [02 · Modeling](02_modeling.ipynb) | Fit the classifiers on a fictional example, recompute the paired accuracy difference and inspect real study results | Files in this repository |
| [Evaluation plan](evaluation_plan.md) and [results](results.md) | Compare the choices made before scoring with the reported results | Public |
| [Label validation](topic_comparison.md) | Compare both blind reviews and their limitations | Aggregate tables are public. Rescoring requires the matching private ratings. |

### Run the public checks

Use Python 3.14 and a notebook editor. The following PowerShell commands start in the repository root. Replace the Windows interpreter path with `.venv/bin/python` on macOS or Linux.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-review.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Open `02_modeling.ipynb`, select the virtual environment as the kernel, set the working directory to the repository root and run all cells. The example uses the actual [model functions](behavior.py) on fictional sequences. The remaining cells calculate statistics from [aggregate tables](model_summary.json). Recomputing the original fits and intervals requires private data. The tests check the fictional pipeline, published arithmetic and notebook structure.

## For a private rerun

Use a separate checkout with a dedicated parent directory. The scripts store private files under `../private/` beside the checkout. A second export in the same location can overwrite the database or invalidate review pairs. Keep history, ratings and generated text out of Git.

1. Install `requirements.txt` in the same environment. This adds the model dependencies. Use the same environment's Python for all commands below.
2. Run `python audit_history.py <history>`, then `python prepare_history.py <history>`. Replace `<history>` with a quoted path to the original English watch-history JSON or Takeout ZIP. Run the first notebook here if desired.
3. Follow the [topic commands](README.md#reproduce-the-topic-analysis) in order. Only the model download needs a connection after installation. The encoder uses [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) at the revision pinned in [embed_titles.py](embed_titles.py). The observations all come from personal history. The pretrained encoder supplies text features.
4. For the optional review experiments, use only the ratings for the corresponding pair order. See the [review comparison](topic_comparison.md). Never overwrite an existing frozen sample.
5. Run `python plot_behavior.py` for the earlier sessions and `python evaluate.py` for the main evaluation. Run `python plot_final.py <history>` and `python model_summary.py <history>` to regenerate final figures and aggregate results, including alternate gaps. These commands overwrite published outputs in the checkout. Inspect changes before sharing.
6. Rerun the modeling notebook. Results and narrative refer to one specific history. Different exports require rechecking dates, coverage, label quality and written conclusions.

## Code map

- **Import and cleaning** · [audit_history.py](audit_history.py), [prepare_history.py](prepare_history.py)
- **Label assignment** · [embed_titles.py](embed_titles.py), [cluster_topics.py](cluster_topics.py), [keyword checks](check_groups.py)
- **Blind review** · [review_topics.py](review_topics.py), [validate_topics.py](validate_topics.py), [improve_topics.py](improve_topics.py), [confirm_topics.py](confirm_topics.py)
- **Models and evaluation** · [behavior.py](behavior.py), [evaluate.py](evaluate.py), [model_summary.py](model_summary.py)
- **Plots** · [clustering](plot_topics.py), [development](plot_behavior.py), [final](plot_final.py)

The published summary includes pooled counts, rates and uncertainty bounds. It contains no per-session rows, titles, video IDs, channel URLs, embeddings or individual review decisions.
