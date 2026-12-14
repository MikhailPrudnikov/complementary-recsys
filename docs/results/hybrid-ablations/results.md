# Which signals help Hybrid?

We froze the weight selection rule from the [full benchmark](../full-matrix/README.md) and reran ranking on 27 saved Mixed checkpoints. Each domain has three nested BUY fractions and seeds 42–44. We also used 27 corresponding Buy-only checkpoints to isolate two uses of VIEW. The original matrix remains unchanged. We did not have the matching Cosmetics checkpoints for these ablations.

## Removing one signal at a time

Hybrid Val combines standardized Mixed, incoming BUY popularity and graph context scores within a query. Context averages three standardized signals. Two count BUY and VIEW links from the source category. The third follows a VIEW link from the source and a BUY link from the intermediate item, dividing by its outgoing BUY degree.

We set one coefficient to zero and normalize the other two to sum to one, keeping their ratio fixed. No weights are fitted on test. Numbers below are mean test NDCG@10 across the three training seeds. The final column is full minus no Mixed. Each row uses the same queries and candidate mask for all four rankings.

| Domain | BUY | Full | No Mixed | No popularity | No context | Mixed difference [95% interval] |
|---|---:|---:|---:|---:|---:|---|
| Amazon | 100% | 0.5448 | 0.5268 | 0.5351 | 0.5069 | +0.0180 [0.0143, 0.0219] |
| Amazon | 50% | 0.5301 | 0.5121 | 0.5162 | 0.4992 | +0.0181 [0.0144, 0.0217] |
| Amazon | 25% | 0.5071 | 0.4919 | 0.4882 | 0.4821 | +0.0152 [0.0112, 0.0191] |
| Electronics | 100% | 0.2695 | 0.2590 | 0.2695 | 0.2271 | +0.0106 [0.0038, 0.0184] |
| Electronics | 50% | 0.2488 | 0.2408 | 0.2488 | 0.2157 | +0.0080 [0.0009, 0.0158] |
| Electronics | 25% | 0.2288 | 0.2276 | 0.2288 | 0.1871 | +0.0012 [-0.0068, 0.0100] |
| Retailrocket | 100% | 0.2259 | 0.2109 | 0.2254 | 0.1971 | +0.0150 [0.0083, 0.0217] |
| Retailrocket | 50% | 0.2300 | 0.2111 | 0.2352 | 0.1876 | +0.0190 [0.0114, 0.0266] |
| Retailrocket | 25% | 0.2351 | 0.1921 | 0.2351 | 0.1859 | +0.0429 [0.0326, 0.0534] |

Removing context gave the largest drop in all nine conditions. Removing Mixed lowered mean NDCG@10 in all nine. Eight intervals exclude zero. At 25% BUY on Electronics the interval crosses zero. A zero popularity coefficient on Electronics and at 25% BUY on Retailrocket explains the identical no-popularity scores in those rows. This intervention does not remove indirect frequency effects.

Each interval uses 4,000 paired bootstrap draws over source items with replacement, preserving their category groups. We average per-query effects over seeds before sampling, then divide each draw's total by its query count. Intervals are conditional on the three seeds and one mask. We report the 2.5th and 97.5th percentiles without multiplicity adjustment. These are exploratory comparisons on a previously inspected test set.

## Two different catalog controls

The fixed-weight ablation measures what happens if a component is removed from the selected mixture. The independently tuned catalog control instead chooses from five popularity/context combinations on validation. The full model uses a separate grid of 20, each assigning Mixed at least 25%. In the original four-domain matrix, Hybrid Val beats the tuned catalog control in six of twelve conditions, all three fractions on Amazon and Retailrocket. In Electronics at full BUY, the original tuned catalog result is 0.2706 versus 0.2681 for the original Hybrid Val. Setting the Mixed coefficient to zero in the fixed Electronics recipe leaves only context, which explains why these comparisons can differ.

## Where VIEW enters the model

At fixed Hybrid Val weights, replace Mixed with Buy-only or replace the context block with its standardized BUY feature at the full context weight. The last column changes both. None of these variants rebuilds the upstream catalog or retunes the weights.

| Domain | BUY | Full | Buy-only tower | BUY-only context | Both changes |
|---|---:|---:|---:|---:|---:|
| Amazon | 100% | 0.5448 | 0.5394 | 0.5395 | 0.5334 |
| Amazon | 50% | 0.5301 | 0.5255 | 0.5164 | 0.5103 |
| Amazon | 25% | 0.5071 | 0.4979 | 0.4899 | 0.4793 |
| Electronics | 100% | 0.2695 | 0.2636 | 0.2626 | 0.2511 |
| Electronics | 50% | 0.2488 | 0.2427 | 0.2385 | 0.2252 |
| Electronics | 25% | 0.2288 | 0.2250 | 0.2030 | 0.1905 |
| Retailrocket | 100% | 0.2259 | 0.2173 | 0.1987 | 0.1896 |
| Retailrocket | 50% | 0.2300 | 0.2123 | 0.1920 | 0.1728 |
| Retailrocket | 25% | 0.2351 | 0.2117 | 0.1913 | 0.1445 |

On Retailrocket at 25% BUY the graph intervention costs 0.0438, while replacing Mixed costs 0.0234. Applying both costs 0.0905. The effects need not add because rank positions change discretely.

## Reproducibility

Replaying the stored Mixed models twice produced equal per-query values. The selected weights matched the published ones. Across the nine cells the maximum absolute difference in mean NDCG@10 from the original matrix was 0.0034 for Hybrid Val and 0.0070 for Hybrid Equal. For that reason all intervention differences use the replay's own full score. The source of the residual difference is unresolved.

In an additional Electronics check at 100% BUY, two runs starting from fresh CPU training at seeds 42–44 selected weights (0.25, 0, 0.75) and both gave 0.2687 NDCG@10 on 461 queries. This is a repeatability check in one environment. The published value is 0.2681.

Run from the repository root with Python 3.12. The replay used NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0. The archive check only needs NumPy.

```bash
python scripts/neural_validation/full_matrix/verify_hybrid.py
python -m pytest -q
```

For a fresh experiment, prepare the original [frozen catalogs](../../../scripts/neural_validation/README.md) matching the [benchmark hashes](../full-matrix/benchmarks.json). To reuse saved training runs set MODELS to their parent directory and skip the first Python call. New training may yield different checkpoints. In strict replay the program stops if validation selects different weights. Use a fresh output directory and keep the published tables intact.

```bash
export PYTHONPATH=src:scripts/neural_validation
MODELS=runs/hybrid-training
python scripts/neural_validation/run_study.py --datasets amazon electronics retailrocket \
  --models mixed buy --fractions 1.0 0.5 0.25 --seeds 42 43 44 --mask-seed 1729 \
  --output "$MODELS" --device cpu
for d in amazon electronics retailrocket; do
  python scripts/neural_validation/full_matrix/hybrid_ablation.py "$d" \
    --data "data/controlled/$d" --models "$MODELS/$d-retrieval" \
    --output runs/hybrid-replay --buy-control
done
python scripts/neural_validation/full_matrix/verify_hybrid.py runs/hybrid-replay
python scripts/neural_validation/full_matrix/hybrid_cpu_replay.py \
  data/controlled/electronics runs/electronics-cpu-repeats
```

Each domain directory contains summary.csv (weights, means and intervals), seeds.csv (runs and checkpoint hashes), checks.csv (replay minus published values), and view-paths.csv (two VIEW interventions). In the summary files full_minus_variant is positive when the full model wins. The paired and view NPZ files hold only local cluster numbers, variant names and metric arrays with axes seed, query, variant and metric (NDCG, Recall). They omit item IDs, user IDs, model weights and raw interaction data. The verifier recalculates both sets of intervals and compares the seed metrics with the published baseline deltas.

## Final report scope

Export the 23 retrieval variants used in the report from the frozen 25-model matrix. This yields 276 rows across the four catalogs and three BUY fractions. The command checks completeness and common query counts, then prints comparisons using unrounded means. Use a new destination file.

```bash
python scripts/neural_validation/full_matrix/report_results.py --output runs/report/retrieval.csv
```

Graph Tower stays in the historical archive. Graph Buy and Graph Mixed are separate path baselines. Catalog-only is retained solely as a diagnostic control for Hybrid. Adapter is a residual correction on a frozen Mixed model. The personalization comparison uses separate user catalogs and its own [table](../full-matrix/personalization.csv).

For new runs follow the [controlled preparation steps](../../../scripts/neural_validation/README.md). Use the report option below to omit Graph Tower. The main runner covers 21 retrieval variants, including Hybrid Equal. The two additional variants, HOSVD BUY and Hybrid Val, require the extra commands. The export above reads the archived matrix by default. It does not silently substitute new runs into the published results.

```bash
export PYTHONPATH=src:scripts/neural_validation
python scripts/neural_validation/run_study.py --report --output runs/full-matrix/neural
for d in amazon electronics retailrocket cosmetics; do
  python scripts/neural_validation/full_matrix/compare_hosvd.py "$d"
  python scripts/neural_validation/full_matrix/validate_blend.py "$d"
done
```

To reproduce the reduced BUY protocol, use the controlled runner. The pilot trainer and earlier tuned follow-ups have different sampling or scoring settings. In the controlled pipeline, the training mask is applied before sampling negatives. The evaluation mask still uses the full training history and, for temporal test sets, the validation purchases. The experiment measures sensitivity to training supervision with fixed candidates.
