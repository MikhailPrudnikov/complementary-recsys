# Neural retrieval on Amazon and Electronics

## Fixed test sets

Mean NDCG@10 over three independently trained rankings. These follow-ups use different seeds and validation-selected settings, so the backbone scores differ from the [main comparison](README.md). The backbone is Pretrain→Buy on Amazon and Mixed on Electronics. The adapter fits a new ranking head to frozen embeddings. The graph towers use item features and separate BUY and VIEW neighborhoods. Each neural ranker returns its own dot product. The hybrid is the validation-selected blend reported [separately](hybrid.md).

| Dataset | Purchases | MostPopular | Backbone | Adapter | Graph towers | Hybrid |
|---|---:|---:|---:|---:|---:|---:|
| Amazon | 100% | 0.4796 | 0.4822 | 0.5123 | 0.5154 | 0.5498 |
| Amazon | 50% | 0.4724 | 0.4611 | 0.4877 | 0.4904 | 0.5350 |
| Amazon | 25% | 0.4572 | 0.4372 | 0.4440 | 0.4565 | 0.5105 |
| Electronics | 100% | 0.2672 | 0.2583 | 0.2430 | 0.2681 | 0.2751 |
| Electronics | 50% | 0.2645 | 0.2377 | 0.2191 | 0.2524 | 0.2538 |
| Electronics | 25% | 0.2377 | 0.2224 | 0.1997 | 0.2123 | 0.2332 |

On Amazon, both neural changes beat MostPopular on NDCG@10 and Recall@10 at 100% and 50% BUY. At full density the adapter gained 0.0327 NDCG@10 (paired 95% interval 0.0266–0.0389). Neither neural change reliably beat popularity at 25% BUY or on the fixed Electronics test. On Electronics at full density the graph towers improved Recall@10 from 0.4076 to 0.4320. These test splits had been used for earlier model comparisons.

**Graph features on Electronics.** Unlike the main comparison, the graph towers use the original catalog token, which records whether an item appeared in any training BUY or VIEW pair before subsampling. At 25% BUY, one of 47,947 items retains an ID solely because of a hidden training pair. This affects the input features, not the sampled graph edges. No validation or test purchases enter these features.

## Six successive Electronics windows

Each row trains on all events before the start and evaluates novel purchase pairs in the next 10% of events. Windows use the catalog and product attributes known at training time. All models were refit with fixed settings. The last two periods include events used in the original validation and test.

| Start (UTC) | End (UTC) | Queries | MostPopular | Mixed | Adapter | Graph towers |
|---|---|---:|---:|---:|---:|---:|
| 2020-11-26 | 2020-12-14 | 245 | 0.2520 | 0.2721 | 0.2204 | 0.2170 |
| 2020-12-14 | 2021-01-01 | 361 | 0.3041 | 0.3234 | 0.2862 | 0.2956 |
| 2021-01-01 | 2021-01-16 | 229 | 0.1620 | 0.1835 | 0.1507 | 0.1688 |
| 2021-01-16 | 2021-01-30 | 445 | 0.2891 | 0.2816 | 0.2405 | 0.2890 |
| 2021-01-30 | 2021-02-13 | 430 | 0.2014 | 0.2147 | 0.2170 | 0.2303 |
| 2021-02-13 | 2021-02-28 | 458 | 0.2879 | 0.2696 | 0.2522 | 0.2781 |

Mixed beat popularity on NDCG@10 in four of six windows (equal-window mean 0.2575 vs 0.2494) and on Recall@10 in five (0.4212 vs 0.3841). In one and four windows respectively, the paired 95% interval by source item excluded zero in favor of Mixed. MostPopular led both metrics in the final window.

With the *original frozen* January training history, the graph model improved from 0.2303 on validation to 0.2681 on test. Popularity improved more, from 0.2014 to 0.2672. The share of target items with at least five distinct training purchase partners rose from 42% to 50% of directed positive edges. The final rolling window incorporates two more weeks of training, so its scores differ from the original test.

## Reproduce the comparisons

Follow the [catalog preparation and environment instructions](../../../scripts/neural_validation/README.md) and install SciPy (`python -m pip install scipy==1.18.1`). Use the item-ID catalog for Electronics. Run the commands below from `scripts/neural_validation`. Set `DATA` to a prepared catalog and `OUT` to a new directory. Reported runs used MPS. [Per-seed NDCG@10 and Recall@10](neural_followup.csv) cover the fixed and rolling runs.

For a fixed catalog, train the backbone with the corresponding entry in [hybrid_settings.json](hybrid_settings.json). Amazon at full BUY uses:

```sh
python -m recsys.controlled --data "$DATA" --output "$OUT/backbone" \
  --model pretrain --view-scope all --buy-fraction 1 --dim 256 --lr 0.001 \
  --view-weight 0.3 --steps 3000 --seed 732 --device mps
python replay_followup.py --data "$DATA" --method adapter --seed 732 \
  --checkpoint "$OUT/backbone/last.pt" --device mps
python replay_followup.py --data "$DATA" --method graph --seed 812 --device mps
```

For 50% or 25%, set the backbone fraction and pass `--buy-percent 50` or `25` to both replay commands. Adapter runs use seeds 732–734 with matching backbone seeds. Graph runs use seeds 812–814. The adapter family was selected on validation: shared linear maps with or without a 16-dimensional item residual, and 100 or 350 updates. The graph search compared product features alone, VIEW neighbors, BUY neighbors and both, at 120 and 360 updates. The six selected graph settings use both relations, 360 steps on Amazon and 120 on Electronics. For each training batch, the BUY neighborhood excludes both directions of every supervised pair in that batch.

For example, reproduce the last Electronics window with:

```sh
python prepare_electronics.py --raw "$RAW" --item-id --window-start 90 --output "$OUT/catalog"
python -m recsys.controlled --data "$OUT/catalog" --output "$OUT/mixed" \
  --model mixed --view-scope cross-category --lr 0.0015 --view-weight 0.8 \
  --dim 256 --steps 1400 --seed 732 --device mps
python replay_followup.py --data "$OUT/catalog" --window --method adapter \
  --seed 732 --checkpoint "$OUT/mixed/last.pt" --device mps
python replay_followup.py --data "$OUT/catalog" --window --method graph --seed 812 --device mps
```

Set `RAW` to the Electronics CSV or its single-file ZIP. The window starts are 40, 50, 60, 70, 80 and 90. The adapter command reports both the original backbone and the adapted head. Both replay commands evaluate the same deterministic popularity ranking.
