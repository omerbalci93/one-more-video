# One More Video? Predictability, Exploration, and Topic Persistence on YouTube

DSA210 course project

## Research question

How much better can I predict the topic of my next YouTube video from my last five videos than from my last one? When do I stay on a topic, switch topics, or explore a channel I haven't seen before in my recorded history?

## Planned analysis

- Group my YouTube Takeout watch events into viewing sessions and assign topics from video titles with a local text model.
- Compare a topic-frequency baseline, a one-step Markov model and a five-video classifier on the same later sessions and prediction opportunities. Evaluate next-topic predictions only when another video is observed in the session.
- Measure the probability of continuing a streak after two consecutive same-topic videos. Separate topic switches from session endings. Estimate when half the streaks have ended.
- If channel identifiers are available, measure how often a previously unseen channel appears within a familiar topic.
- Present the results with a topic survival curve and a transition heatmap.

## Data

The project uses my own YouTube watch history. The raw export stays local. The analysis describes recorded viewing choices and does not establish what YouTube recommended or what caused a click.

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
