# Final report data

| Report | Measurements |
| --- | --- |
| Table 7a | [Cosmetics ablations by seed](fixed-check.csv). Average the three rows with `buy=100` for `full`, `no-mixed`, `no-pop` and `no-context`. Models were retrained on the same split for this separate run. Use the full score from this run for all ablation differences. |
| Table 12 | [Hybrid Val timings](timing.csv). Medians of `fit_val_s` and `rank_s` cover training with weight selection and ranking all 42,523 queries with feature preparation. |
| Amazon audit | [Ratings for 464 unique pairs](ratings.csv). Three blinded sessions of the same language model rated the first results of six methods on 200 queries. |

[Download the reproduction files](reproduction.zip) and unzip them in a separate directory. Run the following checks there with Python 3.12 and NumPy.

```bash
(cd cosmetics && python3 check_archive.py)
(cd judge && python3 analyze.py)
```

Each directory includes its own reproduction instructions. The archive contains aggregated scores, per-query metrics, votes, input checksums and scripts. Original event logs, product descriptions and model checkpoints are excluded.
