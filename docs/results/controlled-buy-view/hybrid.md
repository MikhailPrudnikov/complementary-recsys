# Validation-selected hybrid on test

This follow-up to the [main comparison](README.md) combines the trained two-tower score with catalog statistics. Settings were picked on a source-wise partition of validation and checked on its other partition. All six configurations and the three confirmation seeds (732–734) were fixed before this hybrid evaluation. The same test split had previously been used for reporting other models. No model was refit or selected on these results.

## Results

Means over the three individual rankings. Within each cell, NDCG@10 / Recall@10. The final column is the absolute hybrid minus MostPopular difference in NDCG@10 with a paired 95% percentile bootstrap interval (4,000 source-item cluster draws, conditional on the three seeds, unadjusted for multiple comparisons).

| Dataset | BUY | MostPopular | Neural only | Catalog only | Hybrid | Difference [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Amazon | 100% | 0.4796 / 0.6964 | 0.4822 / 0.7076 | 0.5253 / 0.7325 | 0.5498 / 0.7644 | +0.0702 [+0.0636, +0.0769] |
| Amazon | 50% | 0.4724 / 0.6839 | 0.4611 / 0.6894 | 0.5105 / 0.7144 | 0.5350 / 0.7498 | +0.0626 [+0.0559, +0.0693] |
| Amazon | 25% | 0.4572 / 0.6542 | 0.4372 / 0.6538 | 0.4888 / 0.6853 | 0.5105 / 0.7165 | +0.0533 [+0.0468, +0.0597] |
| Electronics | 100% | 0.2672 / 0.4076 | 0.2583 / 0.4350 | 0.2590 / 0.4071 | 0.2751 / 0.4434 | +0.0079 [-0.0049, +0.0208] |
| Electronics | 50% | 0.2645 / 0.4062 | 0.2377 / 0.4125 | 0.2515 / 0.3950 | 0.2538 / 0.4101 | -0.0107 [-0.0278, +0.0069] |
| Electronics | 25% | 0.2377 / 0.3646 | 0.2224 / 0.3778 | 0.2459 / 0.3950 | 0.2332 / 0.3784 | -0.0045 [-0.0264, +0.0187] |

Amazon has 5,677 test queries from 3,056 source items. The hybrid improved both metrics over MostPopular at all three purchase fractions. Electronics has 461 queries from 147 sources. At full BUY the hybrid gained .0079 in NDCG@10 (interval crosses zero) and .0357 in Recall@10 (95% interval +.0120 to +.0587). At 50% and 25% its mean NDCG@10 fell below MostPopular. The validation gains on Electronics did not generalize consistently.

## Ranking signals

The query tower takes the source item and requested category; the candidate tower takes the target item. Their normalized embeddings give a cosine score. On Amazon the towers first learn co-views and then co-purchases (Pretrain→Buy). On Electronics they learn a shared score for co-purchases and cross-category co-views (Mixed).

Within each eligible candidate set, standardize the neural score and log purchase frequency separately. The context score is the mean of three standardized log(1+x) features: candidate purchase frequency from source-category items, candidate view frequency from source-category items, and the sum of source → co-view neighbor → co-purchase candidate paths, weighting each neighbor by its inverse outgoing purchase degree. All features use training edges; purchase features use the visible fraction. MostPopular and the catalog-only ranking are reported separately. The latter uses its own validation-selected mixture of purchase popularity and context. Ties use catalog index.

The Amazon hybrid uses 55% neural, 13.5% popularity and 31.5% context for every fraction. Electronics uses 90% neural and 10% context at 100% BUY, and 55% neural and 45% context at 50% and 25%. A zero direct popularity weight still allows purchase counts to enter through context.

## Reproduction

Use the [benchmark preparation instructions](README.md) and install SciPy (the run used 1.18.1). The [fixed configurations](hybrid_settings.json) contain the six training recipes, seeds, dataset fingerprints and blend settings. In that file each two-number blend is the neural weight and the share of the remaining weight assigned to context. [Per-seed test metrics](hybrid_test.csv) report all four methods.

For Amazon at full BUY, run the following from `scripts/neural_validation` with DATA pointing to the prepared catalog and OUT to a fresh output directory:

```sh
for SEED in 732 733 734; do
  python -m recsys.controlled --data "$DATA" --output "$OUT/seed-$SEED" \
    --model pretrain --view-scope all --buy-fraction 1 --dim 256 --lr 0.001 \
    --view-weight 0.3 --steps 3000 --seed "$SEED" --device mps
done
python eval_hybrid.py --data "$DATA" --key amazon-100 \
  --settings ../../docs/results/controlled-buy-view/hybrid_settings.json \
  --checkpoints "$OUT/seed-732/last.pt" "$OUT/seed-733/last.pt" "$OUT/seed-734/last.pt" \
  --output "$OUT/test"
```

For another condition use its key, training parameters and fraction from the same JSON. Inference uses CPU, matching the validation hybrid scorer. The evaluator checks the benchmark fingerprint, stored training configuration and seed order, and writes per-query scores and the mean of the three runs.
