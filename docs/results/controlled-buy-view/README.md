# Controlled buy/view retrieval on held-out purchases

The query is a source product and a target category. Each method ranks the eligible catalog in that category. Across all three catalogs and all three purchase fractions, pooling views and purchases with one head (Mixed) beat both purchase-only training and separate heads (Shared). Category popularity remained competitive, particularly on Electronics.

[Neural retrieval on Amazon and Electronics](neural_followup.md) compares the tuned towers with popularity on fixed test sets and six successive Electronics windows.

[Validation-selected hybrid on test](hybrid.md) reports a follow-up on Amazon and Electronics with frozen weights and the same candidate masks.

## Test results

Mean NDCG@10 on the same three seeds (42–44) for every neural model. MostPopular is deterministic. The [original runs](runs.csv) include five additional seeds for the two-tower models. [Transformer runs and costs](transformer.csv) give both metrics for each of the 27 fixed final checkpoints.

| Dataset | BUY | MostPopular | Buy-only | Mixed | Shared | Pretrain→Buy | Transformer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amazon | 100% | 0.4796 | 0.4586 | 0.4709 | 0.4628 | 0.4861 | 0.4286 |
| Amazon | 50% | 0.4724 | 0.4406 | 0.4575 | 0.4492 | 0.4659 | 0.4204 |
| Amazon | 25% | 0.4572 | 0.4104 | 0.4358 | 0.4185 | 0.4364 | 0.4118 |
| Electronics | 100% | 0.2672 | 0.1852 | 0.2271 | 0.1890 | 0.2045 | 0.2389 |
| Electronics | 50% | 0.2645 | 0.1782 | 0.2157 | 0.1852 | 0.1862 | 0.2188 |
| Electronics | 25% | 0.2377 | 0.1578 | 0.1871 | 0.1663 | 0.1628 | 0.2170 |
| Retailrocket | 100% | 0.1619 | 0.1628 | 0.1854 | 0.1688 | 0.1458 | 0.1492 |
| Retailrocket | 50% | 0.1528 | 0.1418 | 0.1787 | 0.1439 | 0.1386 | 0.1476 |
| Retailrocket | 25% | 0.1451 | 0.1333 | 0.1859 | 0.1431 | 0.1237 | 0.1510 |

<details>
<summary>Recall@10 on the same seeds</summary>

| Dataset | BUY | MostPopular | Buy-only | Mixed | Shared | Pretrain→Buy | Transformer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Amazon | 100% | 0.6964 | 0.6748 | 0.6883 | 0.6788 | 0.7095 | 0.6369 |
| Amazon | 50% | 0.6839 | 0.6516 | 0.6740 | 0.6635 | 0.6902 | 0.6249 |
| Amazon | 25% | 0.6542 | 0.6124 | 0.6447 | 0.6258 | 0.6537 | 0.6101 |
| Electronics | 100% | 0.4076 | 0.3169 | 0.3915 | 0.3300 | 0.3500 | 0.4062 |
| Electronics | 50% | 0.4062 | 0.2943 | 0.3518 | 0.3087 | 0.3171 | 0.3559 |
| Electronics | 25% | 0.3646 | 0.2551 | 0.3145 | 0.2801 | 0.2901 | 0.3640 |
| Retailrocket | 100% | 0.2895 | 0.2962 | 0.3527 | 0.3125 | 0.2830 | 0.3003 |
| Retailrocket | 50% | 0.2782 | 0.2678 | 0.3358 | 0.2756 | 0.2794 | 0.3008 |
| Retailrocket | 25% | 0.2499 | 0.2457 | 0.3413 | 0.2650 | 0.2435 | 0.3027 |

</details>

<details>
<summary>Model sizes and MPS timings</summary>

Mean recorded wall times across the same three seeds and purchase fractions for each catalog. Pretraining includes both phases. Full test ranking includes candidate encoding. These runs took place at different times on the same laptop.

| Dataset | Model | Trainable parameters | Training (s) | Full test ranking (s) |
| --- | --- | ---: | ---: | ---: |
| Amazon | Buy-only | 3321794 | 21.8 | 1.6 |
| Amazon | Mixed | 3321794 | 32.9 | 1.58 |
| Amazon | Shared | 3461572 | 33.9 | 1.66 |
| Amazon | Pretrain→Buy | 3321794 | 45.9 | 1.41 |
| Amazon | Transformer | 4000577 | 81.6 | 20.2 |
| Electronics | Buy-only | 4957090 | 10.6 | 0.26 |
| Electronics | Mixed | 4957090 | 14.1 | 0.26 |
| Electronics | Shared | 5096868 | 14.5 | 0.26 |
| Electronics | Pretrain→Buy | 4957090 | 19.8 | 0.26 |
| Electronics | Transformer | 5635873 | 32.1 | 2.16 |
| Retailrocket | Buy-only | 16235394 | 21.0 | 0.76 |
| Retailrocket | Mixed | 16235394 | 29.9 | 0.94 |
| Retailrocket | Shared | 16375172 | 28.8 | 0.73 |
| Retailrocket | Pretrain→Buy | 16235394 | 42.6 | 0.79 |
| Retailrocket | Transformer | 16914177 | 47.8 | 5.19 |

</details>

Across the nine matched comparisons, the Transformer exceeded MostPopular in 1, Mixed in 3 and Shared in 5 by mean NDCG@10. On Retailrocket at 25% BUY, its NDCG gain over MostPopular was 0.0058 (paired 95% source-bootstrap interval −0.0034 to 0.0153). Its Recall@10 gain was 0.0529 (0.0359 to 0.0713). Intervals use 4,000 draws over source items, conditional on the three seeds, without multiplicity adjustment.

**Training protocol.** First select a nested fraction of unordered training purchase pairs, keeping both observed directions together. Then draw positive examples and category-matched negatives using only the visible directed edges of that relation. The same seed gives identical BUY batches across models. Views use their own stream. MostPopular counts destination frequency in visible BUY. At evaluation, self and all original training purchases are masked for every fraction. On the two temporal datasets previously bought validation pairs are also masked on test. Amazon uses a static grouped split. Each model sees the same candidate set within a dataset. The test sets contain 5,677 queries on Amazon, 461 on Electronics and 931 on Retailrocket.

**Controls.** Shuffling VIEW edges preserves item degrees and category-pair counts. At 25% BUY on Retailrocket, real edges beat all five reshuffles averaged over seeds 42–44 (mean difference +.0100 NDCG@10). On Amazon the same comparison gave −.0007; on Electronics it gave −.0106. With all Amazon purchases, two passes over the same BUY batches scored 0.4883 versus 0.4865 for Pretrain→Buy (eight seeds for both). Extra updates alone can therefore explain the apparent gain over one pass. Same-category and cross-category views, alternating training, and alternative masks for BUY sparsity are recorded separately in the CSV.

**Scope.** The [original table](runs.csv) contains 843 test evaluations: 736 new fits, 84 previously trained checkpoints and 23 popularity evaluations. Co-purchase is a proxy for complementarity. These results measure retrieval of held-out purchases. In a separate follow-up, the two-token Transformer was trained and evaluated in all nine fixed-test conditions. The earlier validation results use a different protocol. Across seeds 42–44 its mean NDCG@10 was .4364 on Amazon and .1036 on Electronics without item IDs, compared with .4626 and .0694 for Shared. The [eight extra validation runs](validation_repeats.csv) repeat Pretrain and Transformer with seeds 43 and 44. Seed 42 is already listed in the original validation table.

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

For a Transformer run use, for example, `--run retailrocket_transformer_b25_s42_baseline_all_m1729` with the Retailrocket catalog and a fresh output directory. The Transformer scores each pair using four tokens: relation (BUY or VIEW), source item, candidate and requested category. Two self-attention layers update the relation token, which the scoring head reads. Full-category ranking uses BUY. The replay verifies the benchmark fingerprint and uses a fresh output directory. Set `--device cpu` or `--device cuda` on other hardware. Fixed-budget fits use dimension 256, AdamW with learning rate .001, batch size 64, eight negatives and VIEW weight .3. The number of BUY batches is 3,000 on Amazon and 1,200 on the event datasets. Per-query top-10 lists and both metrics are written under `test/`. For validation-only tuning run `python -m recsys.controlled` from `scripts/neural_validation`; use the fixed final checkpoint of each configuration and select settings on validation. The test numbers above have already been inspected.

To replay one of the historical validation repeats from the repository root:

```sh
python scripts/neural_validation/replay.py --runs-csv docs/results/controlled-buy-view/validation_repeats.csv \
  --run transformer-1.0-43 --dataset electronics-expanded-v2 --data-root scripts/neural_validation/data \
  --output runs/validation-repeat --device mps
```
