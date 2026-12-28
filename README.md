# One More Video? Predictability, Exploration, and Topic Persistence on YouTube

**You get five videos. Can you guess what I’ll watch next?**

Imagine my last five videos were a chess puzzle, a basketball highlight, and three more chess puzzles. What’s video six? Another checkmate, a dunk, or a sudden urge to learn how to bake sourdough?

For my DSA210 project, I’m turning **30,740 video starts** from my YouTube history into a guessing game. One model gets to see the topic of my last video. Another gets the last five. Both have to guess the next topic. Will the extra clues help, or is the last video already giving away the plot?

## Research question

**Does knowing the topics of my last five videos improve next-topic prediction over knowing only the most recent one?**

Two related questions explore what happens inside a rabbit hole.

- **Persistence** — After two videos on the same topic, how many more do I watch before switching topics or ending the session?
- **Exploration** — How often do I stay on the same topic while watching a channel for the first time in the study period?

## What makes prediction tricky?

In the development data, sessions with 51 or more usable starts account for just **3.4% of sessions** with usable data but supply **43.5% of the guesses**. A model could get very good at predicting my longest rabbit holes and still struggle on an ordinary day.

**[Explore the viewing patterns →](01_eda.ipynb)** The charts are ready to read. No downloads required.

## Topic labeling · provisional results

I encoded 29,792 distinct normalized titles locally with multilingual MiniLM. Only the 24,401 distinct development titles were used to fit K-means. The selected centroids assign a provisional label to each of the 30,740 study starts.

![Comparison of development clustering solutions](topic_diagnostics.png)

**Why try ten groups?** Across three seeds, the mean adjusted Rand index reached 0.994. Higher values indicate that runs group the same titles together even when cluster numbers differ. However, a silhouette score of 0.017 indicates substantial overlap. Consistent grouping alone cannot establish topic accuracy.

A diagnostic using six sets of subject keywords matched 4,102 development titles to exactly one set. Both eight and ten clusters scored 0.441 on adjusted Rand agreement with these rough categories. Ten separated fitness and programming more clearly, while gaming titles remained dispersed. The terms were selected after exploring the data, so this is an exploratory check. Cluster numbers remain provisional until a blind pair review.

### Reproduce the topic analysis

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
.\.venv\Scripts\python.exe review_topics.py --ratings "C:\path\outside\repo\ratings.csv"
```

## Planned analysis

- Group my YouTube Takeout watch events into viewing sessions and assign topics from video titles with a local text model.
- Compare a topic-frequency baseline, a one-step Markov model and a five-video classifier on the same later sessions and prediction opportunities. Evaluate next-topic predictions only when another video is observed in the session.
- Measure the probability of continuing a streak after two consecutive same-topic videos. Separate topic switches from session endings. Estimate when half the streaks have ended.
- If channel identifiers are available, measure how often a previously unseen channel appears within a familiar topic.
- Present the results with a topic survival curve and a transition heatmap.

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
- **Sessions.** Tables `sessions_30`, `sessions_45` and `sessions_60` summarize exclusions and possible predictions at each gap in minutes. The primary 45-minute definition reserves the last 20% of whole study sessions for evaluation. The alternative gaps are used only to compare sample sizes here.

## First milestone — check the export

The local audit uses Python 3.10+ and the standard library. Run these commands from the repository root. All tests use fictional records.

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

Tied timestamps, missing titles and unrecognized links interrupt prediction windows. Immediate replays count as separate events. Rows without usable timestamps cannot be placed in sequence and are counted separately. Review these exclusions and check for ads, shared activity, localized placeholders and gaps in coverage before modeling. The audit estimates data availability only. No models have been fitted yet.
