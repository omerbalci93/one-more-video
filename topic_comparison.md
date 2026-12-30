# Can we recover more shared subjects?

The first blind review exposed a problem. K-means split 13 of the 18 pairs I considered related. I tested two ways to address that problem using the same 58 decided development pairs. These results guide model selection. They do not establish performance on new judgments.

| Method | Found out of 18 related pairs | False matches out of 40 | Correct out of 58 | Same-subject F1 |
| --- | ---: | ---: | ---: | ---: |
| Original ten clusters | 5 | 4 | 41 | 0.370 |
| Named categories from titles | 3 | 2 | 41 | 0.261 |
| Named categories with channel history | 5 | 2 | 43 | 0.400 |
| Direct title similarity | 9 | 7 | 42 | 0.529 |
| Similarity with channel history | 6 | 8 | 38 | 0.375 |

**For assigning one label per video**, the channel-aware categories made two fewer false matches than the original clusters. They recovered two missed connections but lost two previously correct ones. This leaves recall at 27.8%. I will keep the original results provisional while checking these categories on new pairs.

**For detecting a connection between two titles**, direct similarity recovered seven missed matches but lost three. It has the highest F1 here. A similar to B and B similar to C does not guarantee A similar to C. This rule cannot directly replace the categories used to predict the next label.

## How the comparison works

- **Named categories.** I wrote four English or Turkish descriptions for each of [16 broad subjects](topic_prompts.py), embedded them with the existing frozen MiniLM model, and normalized each subject's mean vector. The closest subject wins even if the title is ambiguous. These categories were informed by the development data.
- **Channel history.** Blend each title vector with the mean of earlier vectors from its channel, then normalize. With *n* earlier starts, channel weight is *n / (3 × (n + 3))*. Unseen channels use only the title. The weight is an exploratory choice.
- **Direct similarity.** Compare adjacent title vectors by cosine similarity. Five folds keep each session together. In each fold the other four folds choose a threshold maximizing balanced accuracy. Predicted matches are scored only in the excluded fold. The title-only cutoffs ranged from 0.119 to 0.474, showing sensitivity to this small sample.
- **Limits.** The 58 judgments came from one person. The methods were compared after seeing the first review. F1 balances precision and recall for related pairs. Always predicting different gets 40 correct but finds no related pairs.

## Second blind review

I froze the original model, the channel-aware category predictions and the direct title rule (cutoff 0.416 rounded, tuned on all 58 decided pairs) before collecting more judgments. The second review draws one pair from each of 60 randomly selected eligible development sessions. It excludes all original review sessions and normalized titles, including unsure examples. This gives sessions equal weight, so compare methods within the new sample. Reviewers see only titles. No final evaluation sessions enter the comparison.

**The apparent gain from direct similarity did not carry over.** I rated 17 pairs as sharing a subject, 36 as different and 7 as unsure. All three methods were scored on the same 53 decided pairs. An always-different rule gets 36 of 53 right (67.9%) and finds zero related pairs.

| Frozen method | Found out of 17 | False matches out of 36 | Agreement | Same-subject F1 |
| --- | ---: | ---: | ---: | ---: |
| Original ten clusters | 7 | 5 | 38/53 (71.7%) | 0.483 |
| Direct title similarity | 7 | 6 | 37/53 (69.8%) | 0.467 |
| Named categories with channel history | 6 | 4 | 38/53 (71.7%) | 0.444 |

Direct similarity corrected four original errors but introduced five new ones. Channel-aware categories corrected five and introduced five. A one-pair difference gives little reason to switch. The sample is too small to establish equivalence, and it comes from one reviewer. The two reviews use different sampling rules, so I kept their results separate.

**Decision.** Retain the original ten clusters as the prediction target. They missed 10 of 17 related pairs and falsely linked 5 of 36 different pairs. The estimated streak lengths describe repeated cluster assignments. Neither review directly measures how long a human-defined subject lasts.

## Reproduce the comparison

After the original [topic steps](README.md#reproduce-the-topic-analysis), run these commands from the repository root in the project environment. Freeze the review only once. The private page is saved beside the database as `confirm.html`.

```powershell
python topic_prompts.py
python improve_topics.py "C:\path\to\ratings.csv"
python confirm_topics.py --freeze "C:\path\to\ratings.csv"
# After the second review
python confirm_topics.py --score "C:\path\to\confirmation.csv"
```
