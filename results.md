# One More Video? · Final evaluation

**Five clues produced 37 extra correct guesses over one clue. The simplest strategy still won by 126.**

I committed the [evaluation plan](evaluation_plan.md) before computing these scores. The earlier [development comparison](behavior.md) helped shape the research question. The numbers below come from the later sessions reserved for evaluation.

## The guessing game

I trained on 6,702 targets from 686 development sessions and tested on 2,480 targets from 185 later sessions. Of 777 reserved sessions, 592 lacked six consecutive usable starts. The comparison therefore describes longer sequences. Each target was a recorded start with five known predecessors in the same uninterrupted sequence. A target could become context for the following prediction. Neither classifier updated its weights during evaluation.

The [topic model](README.md#topic-labeling--provisional-results) learned ten clusters from development titles. Each classifier uses one-hot encodings of the ordered previous cluster IDs and multinomial logistic regression. The baseline predicts training proportions every time and always selects their mode for its top guess.

| Inputs | Correct | Accuracy | Equal weight per session | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Training frequencies | **576** | **23.23%** | **21.71%** | **2.2436** |
| Last video | 413 | 16.65% | 16.24% | 2.2537 |
| Last five videos | 450 | 18.15% | 17.40% | 2.2587 |

Cluster 7 was the most frequent target in training (974/6,702, 14.5%). Its share rose to 576/2,480 (23.2%) in evaluation. This shift favored a constant guess. Cluster IDs are arbitrary, and I cannot infer why the share changed.

## How much evidence is there?

Five clues rescued 209 misses and lost 172 predictions that one clue got right. The primary difference is **+1.49 percentage points** (95% interval −0.30 to +3.40). The data are compatible with a small disadvantage or a modest benefit. Log loss penalizes confident mistakes. Its difference was +0.0050 (−0.0083 to +0.0167), slightly favoring one clue.

I resampled whole contributing sessions 3,000 times with replacement, using the same draws for both models. This keeps overlapping examples together. The percentile intervals describe variation across sessions for these fitted models. They do not capture retraining uncertainty, labeling errors or longer-term dependence across sessions.

![Paired accuracy differences and session bootstrap intervals](figures/robustness.png)

The primary definition uses a 45-minute gap. Equal session weighting shrank the difference to +1.16 points. Dropping the largest session removed 181 targets and left +1.78 points. With a 30-minute gap the difference was −0.08 points on 2,388 targets. At 60 minutes it was +1.44 on 2,566. Different gap rules change which examples qualify. I retained the original time split and discarded any regrouped sessions containing usable starts from both sides.

The 21–50-start subgroup and ad-omission intervals exclude zero. These exploratory comparisons involve multiple checks with no multiplicity correction. They do not override the primary result. The ad check removes explicitly marked ads before forming sessions, whereas the primary analysis treats them as sequence breaks.

## What happened to the rabbit holes?

Of 547 streaks reaching two starts, 31 had an unknown immediate outcome. Among the 516 with known outcomes, 366 switched (70.9%), 92 continued (17.8%, 95% interval 14.8–21.4%) and 58 ended the session (11.2%). A session ending means an observed gap of at least 45 minutes. Percentages are rounded.

For the full length distribution, 503 streaks had a known ending. Another 13 continued before being interrupted. Excluding those 13 from the curve avoids treating missing follow-up as a switch, though incomplete runs may differ systematically.

| Consecutive starts reached | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete streaks still going | 503 | 79 | 19 | 7 | 3 |

The median number of extra starts was zero. The survival curve crossed 50% at the first additional step. **253 of 673 same-cluster transitions (37.6%)** led to a channel first observed in the study history. This counts all overlapping adjacent pairs and uses earlier development history to identify familiar channels.

## What this can tell us

In the [second blind review](topic_comparison.md#second-blind-review), 10 of 17 human-rated related pairs crossed cluster boundaries. The models predict assigned labels. A streak can end in the data while the viewer stays on the same subject. These results describe one person's recorded starts and do not establish watch duration, Home recommendations or their causal influence.

## Reproduce locally

[Run the second notebook](02_modeling.ipynb) for a public walkthrough with aggregate results and a fictional model fit. The [project map](REPRODUCE.md) explains which steps need private files.

Follow the [database setup](README.md#build-the-dataset-and-run-the-notebook) and [topic assignment steps](README.md#reproduce-the-topic-analysis). In the project environment run the following commands from the repository root. The first uses the private database and assignments. The second also rebuilds gap and ad checks from the same original export and saves both aggregate charts.

```powershell
python evaluate.py
python plot_final.py "C:\path\outside\repo\watch-history.json"
python -m unittest discover -s tests
```

[Evaluation code](evaluate.py) · [Shared model and bootstrap code](behavior.py) · [Figures](plot_final.py)
