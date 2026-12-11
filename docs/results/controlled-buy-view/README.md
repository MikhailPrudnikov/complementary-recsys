# Controlled buy/view retrieval on held-out purchases

The query is a source product and a target category. Each method ranks the eligible catalog in that category. Across all three catalogs and all three purchase fractions, pooling views and purchases with one head (Mixed) beat both purchase-only training and separate heads (Shared). Category popularity remained competitive, particularly on Electronics.

## Test results

Mean NDCG@10 across eight training seeds (42–49) with the default purchase mask. MostPopular is deterministic. [Per-run NDCG@10, Recall@10 and configurations](runs.csv).

| Dataset | Training purchases | MostPopular | Buy-only | Mixed | Shared | Pretrain→Buy |
|---|---:|---:|---:|---:|---:|---:|
| Amazon Musical Instruments | 100% | .4796 | .4582 | .4704 | .4621 | .4865 |
| | 50% | .4724 | .4376 | .4574 | .4483 | .4649 |
| | 25% | .4572 | .4112 | .4378 | .4194 | .4358 |
| REES46 Electronics | 100% | .2672 | .1949 | .2317 | .2011 | .2001 |
| | 50% | .2645 | .1854 | .2169 | .1919 | .1864 |
| | 25% | .2377 | .1570 | .1919 | .1665 | .1535 |
| Retailrocket | 100% | .1619 | .1528 | .1869 | .1611 | .1450 |
| | 50% | .1528 | .1335 | .1756 | .1431 | .1321 |
| | 25% | .1451 | .1262 | .1739 | .1351 | .1244 |

**Training protocol.** First select a nested fraction of unordered training purchase pairs, keeping both observed directions together. Then draw positive examples and category-matched negatives using only the visible directed edges of that relation. The same seed gives identical BUY batches across models. Views use their own stream. MostPopular counts destination frequency in visible BUY. At evaluation, self and all original training purchases are masked for every fraction. On the two temporal datasets previously bought validation pairs are also masked on test. Amazon uses a static grouped split. Each model sees the same candidate set within a dataset. Test query counts are 5,677, 461 and 931 respectively.

**Controls.** Shuffling VIEW edges preserves item degrees and category-pair counts. At 25% BUY on Retailrocket, real edges beat all five reshuffles averaged over seeds 42–44 (mean difference +.0100 NDCG@10). On Amazon the same comparison gave −.0007; on Electronics it gave −.0106. On full Amazon, two passes over the purchase batches reached .4883 against .4865 for Pretrain→Buy, so the extra optimization budget matters. Same-category and cross-category views, alternating training, and alternative masks for BUY sparsity are recorded separately in the CSV.

**Scope.** The table of 843 test evaluations includes 736 new fits, 84 previously trained checkpoints and 23 popularity evaluations. All 435 core configurations finished. The 138 unexecuted reserve configurations concerned additional purchase masks. Co-purchase is a proxy for complementarity. These results measure retrieval of held-out purchases. The relation-token Transformer was evaluated under the earlier validation protocol. Across seeds 42–44 its mean NDCG@10 was .4364 on Amazon and .1036 on Electronics without item IDs, compared with .4626 and .0694 for Shared. The [eight extra validation runs](validation_repeats.csv) repeat Pretrain and Transformer with seeds 43 and 44. Seed 42 is already listed in the original validation table.

## Reproduction

Use Python 3.12 and the dependencies and acquisition commands in the [neural benchmark setup](../../../scripts/neural_validation/README.md). Prepare Amazon and the Electronics **item-ID** variant using those commands. For Retailrocket, extract the three CSV files from the [original dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset). Single-file ZIP inputs are also supported. From the repository root:

```sh
python scripts/neural_validation/prepare_retailrocket.py \
  --events data/raw/events.csv \
  --properties data/raw/item_properties_part1.csv data/raw/item_properties_part2.csv \
  --output data/retailrocket
python scripts/neural_validation/replay_controlled.py \
  --run retailrocket_mixed_b25_s42_baseline_all_m1729 --data data/retailrocket \
  --output runs/retailrocket-mixed-25 --device mps
```

The replay verifies the benchmark fingerprint and uses a fresh output directory. Set `--device cpu` or `--device cuda` on other hardware. Fixed-budget fits use dimension 256, AdamW with learning rate .001, batch size 64, eight negatives and VIEW weight .3. The number of BUY batches is 3,000 on Amazon and 1,200 on the event datasets. Per-query top-10 lists and both metrics are written under `test/`. For validation-only tuning run `python -m recsys.controlled` from `scripts/neural_validation`; use the fixed final checkpoint of each configuration and select settings on validation. The test numbers above have already been inspected.

To replay one of the historical validation repeats from the repository root:

```sh
python scripts/neural_validation/replay.py --runs-csv docs/results/controlled-buy-view/validation_repeats.csv \
  --run transformer-1.0-43 --dataset electronics-expanded-v2 --data-root data \
  --output runs/validation-repeat --device mps
```
