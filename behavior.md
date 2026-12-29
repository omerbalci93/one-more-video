# Does the fifth clue help?

**The five-video model made 15 more correct guesses across 1,371 examples.** That small lead could plausibly disappear on different sessions. The [blind review](README.md#can-a-topic-change-without-the-subject-changing) found that 13 of 18 shared-subject pairs crossed cluster boundaries. These results describe cluster IDs and may understate subject persistence. These are development results only.

![Streak outcomes and prediction accuracy](figures/behavior.png)

## A fair guessing game

Both logistic regressions guess the next cluster on exactly the same uninterrupted sequences. One sees the immediately preceding cluster. The other sees five previous clusters, encoded separately by position. The frequency baseline always guesses the most frequent training cluster and uses the training proportions for probability scores.

The chronological split uses the first 80% of **development** sessions containing usable starts for training (5,331 examples). The remaining development sessions supply 1,371 targets in 118 contributing sessions. The clustering itself used all development titles, so these are exploratory scores. The separate 2,480 final evaluation opportunities are reserved.

| Inputs | Accuracy per prediction | Accuracy averaged across sessions | Log loss ↓ |
| --- | ---: | ---: | ---: |
| Frequency only | 14.4% | 13.7% | 2.2832 |
| Last cluster | 16.8% | 15.0% | **2.2712** |
| Last five clusters | **17.9%** | **15.6%** | 2.2738 |

The accuracy difference is **+1.1 percentage points** with a 95% interval from **−0.9 to +3.0**. Log loss penalizes confident mistakes. Five minus one gives +0.0026 with an interval from −0.0196 to +0.0237. Neither comparison establishes a reliable advantage. Intervals use 3,000 paired session bootstrap samples with the models held fixed. They capture variation across validation sessions, excluding retraining and labeling uncertainty.

## After two in a row

Each uninterrupted cluster streak contributes once, when it reaches two starts. Of 2,324 qualifying streaks, 354 had no known outcome immediately after the pair. Among the other 1,970, **338 continued** (17.2%, session bootstrap interval 15.5–18.9%), 1,365 switched clusters and 267 ended the session. Missing outcomes may be systematic.

![Streak survival on a logarithmic scale](figures/streaks.png)

For the full curve, 1,930 streaks have a known ending. An additional 40 continued past the second start before an interruption. Those count toward the immediate outcome above but are excluded from this complete-streak curve.

| Consecutive starts reached | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete streaks still going | 1,930 | 298 | 76 | 26 | 15 | 6 |

The share falls below half at the very next step. The dashed line raises each starting cluster’s repeat probability to the number of extra steps and averages across these streaks. Longer runs appear more often than this simple Markov estimate suggests. Only six reach seven starts, and the complete-run filter can bias the comparison. This is a descriptive check on the same data used to estimate transitions.

## Switching channels while staying on topic

Among **2,807 adjacent pairs** sharing a cluster, **853 (30.4%)** lead to a channel appearing for the first time in the study period. This counts every adjacent pair, including multiple pairs in a longer run. A first appearance in the export cannot establish first-ever discovery.

![Row percentages for cluster transitions and session endings](figures/transitions.png)

The first-order transition matrix uses 21,279 known outcomes from 25,156 development starts. Rows sum to 100% before rounding. A gap of at least 45 minutes counts as End. Unknown outcomes at interruptions are excluded. Numeric IDs avoid giving mixed clusters misleading subject names. These patterns alone cannot establish recommendation exposure or causation.

## Reproduce

After the [topic assignment steps](README.md#topic-labeling--provisional-results), run `python plot_behavior.py` from the repository root in the project environment. [Analysis code](behavior.py) · [Figure code](plot_behavior.py) · [Tests](tests/test_behavior.py)
