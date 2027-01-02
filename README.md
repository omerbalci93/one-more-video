# One More Video? Predictability, Exploration, and Topic Persistence on YouTube

**You get five videos. Can you guess what I’ll watch next?**

Imagine my last five videos were a chess puzzle, a basketball highlight, and three more chess puzzles. What’s video six? Another checkmate, a dunk, or a sudden urge to learn how to bake sourdough?

For my DSA210 project, I’m turning **30,740 video starts** from my YouTube history into a guessing game. One model gets to see the topic of my last video. Another gets the last five. Both have to guess the next topic. Will the extra clues help, or is the last video already giving away the plot?

## Research question

**Does knowing the topics of my last five videos improve next-topic prediction over knowing only the most recent one?**

Two related questions explore what happens inside a rabbit hole.

- **Persistence** — After two videos on the same topic, how many more do I watch before switching topics or ending the session?
- **Exploration** — How often do I stay on the same topic while watching a channel for the first time in the study period?

## Did five clues beat one?

**Five clues got 37 more guesses right. The winner ignored all five.** Always guessing the most frequent training cluster beat both classifiers on the same 2,480 later starts.

![Accuracy on reserved viewing sessions](figures/final.png)

The five-video lead over one was **1.49 percentage points**. The 95% interval runs from -0.30 to +3.40 points, and the lead disappeared with a shorter session gap. I found no reliable advantage for five clues.

### How deep did the rabbit hole go?

- **Persistence** — After two starts in the same cluster, 17.8% continued, 70.9% switched and 11.2% ended the session, among 516 cases with a known next outcome.
- **Exploration** — 37.6% of same-cluster transitions led to a channel I had yet to encounter in the study period.

A cluster is an imperfect stand-in for a subject. In my second blind review, the model split 10 of 17 pairs I considered related. These numbers describe recorded starts and algorithmic labels.

**[01 · Explore viewing patterns](01_eda.ipynb)** · **[02 · Run the modeling notebook](02_modeling.ipynb)** · [Full evaluation](results.md) · [Transition heatmap](behavior.md)

Both notebooks have saved outputs for GitHub. The second notebook runs with the published summary and a fictional example. [Setup and project map](REPRODUCE.md)

## What makes prediction tricky?

In the development data, sessions with 51 or more usable starts account for just **3.4% of sessions** with usable data but supply **43.5% of the guesses**. A model could get very good at predicting my longest rabbit holes and still struggle on an ordinary day.

**[Explore the viewing patterns →](01_eda.ipynb)** The charts are ready to read. No downloads required.

## Topic labeling · provisional results

I encoded 29,792 distinct normalized titles locally with multilingual MiniLM. Only the 24,401 distinct development titles were used to fit K-means. The selected centroids assign a provisional label to each of the 30,740 study starts.

![Comparison of development clustering solutions](topic_diagnostics.png)

**Why try ten groups?** Across three seeds, the mean adjusted Rand index reached 0.994. Higher values indicate that runs group the same titles together even when cluster numbers differ. However, a silhouette score of 0.017 indicates substantial overlap. Consistent grouping alone cannot establish topic accuracy.

A diagnostic using six sets of subject keywords matched 4,102 development titles to exactly one set. Both eight and ten clusters scored 0.441 on adjusted Rand agreement with these rough categories. Ten separated fitness and programming more clearly, while gaming titles remained dispersed. The terms were selected after exploring the data, so this is an exploratory check. The blind review below checks how often the ten-cluster solution captures shared subjects.

### Can a topic change without the subject changing?

I rated 60 random adjacent title pairs from development sessions without seeing their cluster labels. Two pairs were unclear. Among 58 decided pairs from 55 sessions, the model agreed with me on **41 (70.7%)**. Always guessing different gets 40 right (69.0%).

![Human pair judgments compared with the ten-cluster assignments](figures/review.png)

The key weakness is missed connections. Only 5 of 18 pairs I rated as sharing a subject landed in the same cluster. The model flagged 9 pairs as matches overall, compared with my 18. This could make streaks look shorter. The development sample’s 17.2% continuation rate measures **cluster persistence**. This review does not directly estimate continuation after a two-video streak.

| Groups | Correct out of 58 | Same-subject precision | Same-subject recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| 6 | 36 | 40.0% | 44.4% | 0.421 |
| 8 | 38 | 42.9% | 33.3% | 0.375 |
| 10 | 41 | 55.6% | 27.8% | 0.370 |

The ten-group solution has the highest overall agreement but the lowest recall. Its chance-adjusted agreement (Cohen's kappa) is 0.206. A single reviewer and 18 positive examples limit precision. The comparison across group counts is exploratory.

As an alternative, ranking pairs by cosine similarity of their title embeddings yielded ROC AUC 0.661 on these same decisions. This measures ranking, not accuracy. Any rule tuned on these judgments needs separate validation before being used to claim improved topic matching.

### Can we catch more related videos?

Direct title similarity looked promising on the first review. On a second blind sample, it found **7 of 17** related pairs, exactly as many as K-means, with one extra false match. Channel-aware labels tied K-means on overall agreement. I kept the original clusters for the prediction study. Since they missed 10 of 17 related pairs, a cluster switch is weak evidence of a change in subject.

**[Compare the exploratory results and the second blind review](topic_comparison.md)**

### Reproduce the topic analysis

Start with the [environment and database setup](REPRODUCE.md).

Run these commands from the repository after preparing the database. Only the download step needs network access after dependency installation. Vectors, assignments and review titles stay in the sibling private folder.

```powershell
.\.venv\Scripts\python.exe embed_titles.py --download
.\.venv\Scripts\python.exe embed_titles.py
.\.venv\Scripts\python.exe cluster_topics.py
.\.venv\Scripts\python.exe check_groups.py
.\.venv\Scripts\python.exe plot_topics.py
.\.venv\Scripts\python.exe cluster_topics.py --select 10
.\.venv\Scripts\python.exe review_topics.py
```

The encoder removes generic short-video hashtags, averages non-padding token embeddings and normalizes each vector. For each group count, the fit with the lowest within-cluster sum of squares across three seeds is retained. Silhouette uses a fixed sample of 3,000 development titles. The assignment margin is the relative difference between the nearest and second-nearest centroid distances.

For the blind check, open the private review page locally and rate 60 random consecutive development pairs. Keep the page and ratings outside Git. Run the following command with the saved ratings to compare decisions with cluster matches, including an always-different baseline. Review the confusion table because the two outcomes can be imbalanced. Regenerate assignments and review materials together if the database changes.

```powershell
.\.venv\Scripts\python.exe validate_topics.py "C:\path\outside\repo\ratings.csv"
```

## Data

The project uses my own YouTube watch history. The raw export stays local. The analysis describes recorded viewing choices and does not establish what YouTube recommended or what caused a click.

## Build the dataset and run the notebook

The preprocessing and notebook environment was tested with Python 3.14 on Windows. From the repository root, use an English Takeout watch history file.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe prepare_history.py "C:\path\outside\repo\watch-history.json"
```

Open `01_eda.ipynb` in a notebook editor, choose the virtual environment as the kernel and run all cells from the repository root. The study dates, plots and written interpretations refer to this export. Other exports require reviewing the dates and updating the narrative.

The script creates or refreshes `../private/youtube.sqlite` beside the repository. Keep that file private. It includes titles, video identifiers, channel links and timestamps. The notebook reads only selected fields and displays aggregates.

- **Study window.** Use records from 2023 onward after a gap in coverage. This export resumes in July 2023. Earlier starts stay in the archive. Times use UTC+3.
- **Starts.** The `starts` table preserves repeated plays and adds local calendar fields, session position, prior uninterrupted starts, time since the previous start, channel repeats and first observed channels. Weekdays start at Monday = 0. Channel history restarts at the study boundary.
- **Boundaries.** An excluded record breaks the sequence. The end state distinguishes a following usable start, a session boundary, an interruption and the open end of the export. End state and gaps observed at the prediction target must never become predictor inputs.
- **Sessions.** Tables `sessions_30`, `sessions_45` and `sessions_60` summarize exclusions and possible predictions at each gap in minutes. The primary 45-minute definition reserves the last 20% of whole study sessions for evaluation. The final sensitivity checks rebuild these groups at the original time boundary.

## First milestone — check the export

The local audit uses Python 3.11+ and the standard library. Run these commands from the repository root after installing the review dependencies. Tests use fictional records and public aggregate outputs.

```powershell
python -m unittest discover -s tests -v
python audit_history.py "C:\path\outside\repo\takeout.zip"
```

Keep the archive outside the repository. Provide either a ZIP containing exactly one `watch-history.json` or the watch history JSON file itself. The audit reads the selected file in memory and prints aggregate diagnostics. No network calls, extracted files or saved reports are needed.

| Output | Interpretation |
| --- | --- |
| `marked_ads` | Timestamped records explicitly marked `From Google Ads` in the English export. These interrupt prediction windows. |
| `candidate_starts` | Timestamped records with a recognized video link and a plausible title, excluding marked ads, before removing ties |
| `candidates_with_channel_link` | Candidate starts with a recognizable channel URL in the export's subtitles field |
| `sessions` | Groups of timestamped records separated by gaps of at least 45 minutes. Try `--gap 30` or `--gap 60` for sensitivity checks. |
| `one_video_windows` | Times a usable start follows one usable start in the same session |
| `five_video_windows` | Times a usable start follows five consecutive usable starts. This is the candidate sample for a fair comparison of both models. |
| `sessions_with_five_video_windows` | Distinct sessions that supply at least one such prediction. Overlapping windows from a single session share much of the same history. |
| `max_five_video_windows_per_session` | Largest contribution from any one session. Compare with the total before splitting whole sessions into training and test sets. |
| `sessions_with_3_in_a_row` | Sessions containing at least three consecutive usable starts, before topic labeling |

Tied timestamps, missing titles and unrecognized links interrupt prediction windows. Immediate replays count as separate events. Rows without usable timestamps cannot be placed in sequence and are counted separately. Review these exclusions and check for ads, shared activity, localized placeholders and gaps in coverage before modeling. The audit estimates data availability only. [Run the final analysis](results.md#reproduce-locally) after building the database and assigning topics.
