# Final evaluation plan

Recorded before scoring the reserved sessions. Coverage counts and cluster frequencies were already inspected during preprocessing. All model development and human reviews used the earlier partition.

- Keep the ten MiniLM/K-means centroids fitted on distinct development titles. The outcome is a cluster ID. Human judgments show that cluster changes can miss subject continuity.
- At 45 minutes, use the original chronological 80/20 split by whole study sessions. Fit only on development. Exclusions break sequences. Predict each start after five uninterrupted starts, including overlapping windows. No session endings as targets.
- Compare training frequencies with two one-hot multinomial logistic regressions (L2, C=1, lbfgs, 1,000 iterations). Use either lag one or all five ordered lags. Fit and score on identical rows. No tuning on the reserved data.
- Primary contrast is five minus one in top-choice accuracy, pooled across predictions. Report a paired 95% percentile bootstrap interval from 3,000 whole-session resamples (seed 210). Treat an interval spanning zero as inconclusive. Secondary metric is mean natural-log loss, lower is better.
- Check equal session weights, sessions with 6–20, 21–50 and 51+ usable starts, and exclusion of the largest contributor. Repeat with 30- and 60-minute gaps and with marked ads omitted before grouping. Keep the original time boundary, drop sessions straddling it and refit only the classifiers for these variants. These checks are descriptive.
- Compare repeated-cluster streaks and first-observed channel shares with the earlier analysis. These are secondary descriptions. Do not use outcomes to revise model choices.
