"""Build public aggregate tables from the private study. No event rows are exported."""
import argparse
import json
from pathlib import Path

from audit_history import load_history
from behavior import bootstrap, streaks, windows
from evaluate import evaluate, load
from prepare_history import parse, ROOT


def summarize(d, report, scores):
    train = windows(d[d.period == "development"])
    later = d[d.period == "evaluation"]
    test = windows(later)
    mode = int(train.topic.mode().iloc[0])
    means = scores.groupby("session").mean()
    runs = streaks(later)
    known = runs[runs.outcome != "unknown"]
    complete = runs[runs.end.isin(["next", "session_end"])]
    same = later.topic.eq(later.groupby("sequence").topic.shift())
    return {
        "training_targets": len(train),
        "training_mode": mode,
        "training_mode_count": int(train.topic.eq(mode).sum()),
        "test_mode_count": int(test.topic.eq(mode).sum()),
        "test_targets": len(test),
        "contributing_sessions": len(means),
        "models": {
            name: {"correct": int(scores[f"hit{k}"].sum()),
                   "session_accuracy": float(means[f"hit{k}"].mean()),
                   "log_loss": float(scores[f"loss{k}"].mean())}
            for name, k in [("Frequency",0), ("Last one",1), ("Last five",5)]
        },
        "five_only": int((scores.hit5 > scores.hit1).sum()),
        "one_only": int((scores.hit1 > scores.hit5).sum()),
        "loss_interval": bootstrap(scores.session, scores.loss5-scores.loss1).tolist(),
        "checks": report.round(6).to_dict(orient="index"),
        "outcomes": runs.outcome.value_counts().to_dict(),
        "stay_interval": bootstrap(known.session, known.outcome.eq("stay")).tolist(),
        "streak_counts": [int(complete.extra.ge(i).sum()) for i in range(5)],
        "repeats": int(same.sum()),
        "new_channel_repeats": int(later.loc[same, "first_observed_channel"].sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    data = load()
    table, scores = evaluate(data, parse(load_history(args.history)))
    destination = ROOT / "model_summary.json"
    destination.write_text(json.dumps(summarize(data, table, scores), indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
