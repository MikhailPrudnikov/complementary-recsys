# Full complementary recommendation benchmark

Evaluators and data preparation are based on `16a8e2479584b03e384dda232873da0e8e8bfec7`. Aggregate quality is reported for the frozen test catalog in each data domain. Do not compare latency across different devices.

## Retrieval

Each cell contains NDCG@10 for 100% / 50% / 25% of the training purchase pairs. See `retrieval.csv` for Recall@10, HitRate@10, variation across seeds, test query counts and timing fields where recorded.

| Model | Amazon | Electronics | Retailrocket | Cosmetics |
|---|---:|---:|---:|---:|
| popular | 0.4796 / 0.4724 / 0.4572 | 0.2672 / 0.2645 / 0.2377 | 0.1619 / 0.1528 / 0.1451 | 0.2777 / 0.2784 / 0.2773 |
| buy | 0.4586 / 0.4406 / 0.4104 | 0.1852 / 0.1782 / 0.1578 | 0.1628 / 0.1418 / 0.1333 | 0.2403 / 0.2395 / 0.2370 |
| mixed | 0.4709 / 0.4575 / 0.4358 | 0.2271 / 0.2157 / 0.1871 | 0.1854 / 0.1787 / 0.1859 | 0.2486 / 0.2451 / 0.2450 |
| shared | 0.4628 / 0.4492 / 0.4185 | 0.1890 / 0.1852 / 0.1663 | 0.1688 / 0.1439 / 0.1431 | 0.2470 / 0.2436 / 0.2440 |
| pretrain | 0.4861 / 0.4659 / 0.4364 | 0.2045 / 0.1862 / 0.1628 | 0.1458 / 0.1386 / 0.1237 | 0.2628 / 0.2637 / 0.2623 |
| transformer | 0.4286 / 0.4204 / 0.4118 | 0.2389 / 0.2188 / 0.2170 | 0.1492 / 0.1476 / 0.1510 | 0.2455 / 0.2430 / 0.2415 |
| tucker | 0.4489 / 0.3821 / 0.3041 | 0.1294 / 0.1001 / 0.0809 | 0.0678 / 0.0618 / 0.0633 | 0.1870 / 0.1840 / 0.1630 |
| tucker-buy | 0.4494 / 0.3804 / 0.3110 | 0.1027 / 0.0928 / 0.0817 | 0.0564 / 0.0493 / 0.0534 | 0.1726 / 0.1668 / 0.1481 |
| hosvd | 0.4672 / 0.3915 / 0.3548 | 0.2502 / 0.2498 / 0.2548 | 0.2035 / 0.2042 / 0.2009 | 0.2684 / 0.2682 / 0.2484 |
| hosvd-buy | 0.4925 / 0.4026 / 0.3096 | 0.0949 / 0.0803 / 0.0599 | 0.0747 / 0.0660 / 0.0637 | 0.2138 / 0.2064 / 0.1906 |
| distmult | 0.4538 / 0.3757 / 0.2872 | 0.0699 / 0.0514 / 0.0316 | 0.0582 / 0.0545 / 0.0588 | 0.1430 / 0.1228 / 0.1123 |
| distmult-buy | 0.4528 / 0.3678 / 0.2808 | 0.0699 / 0.0564 / 0.0408 | 0.0546 / 0.0496 / 0.0551 | 0.1355 / 0.1183 / 0.1043 |
| cp | 0.4638 / 0.3728 / 0.2806 | 0.1558 / 0.1440 / 0.1340 | 0.0744 / 0.0672 / 0.0692 | 0.2124 / 0.1966 / 0.1823 |
| cp-buy | 0.4592 / 0.3667 / 0.2668 | 0.1483 / 0.1342 / 0.1145 | 0.0676 / 0.0606 / 0.0617 | 0.1873 / 0.1692 / 0.1606 |
| complex | 0.4555 / 0.3754 / 0.2845 | 0.1055 / 0.0850 / 0.0665 | 0.0606 / 0.0612 / 0.0658 | 0.1412 / 0.1212 / 0.1074 |
| complex-buy | 0.4597 / 0.3703 / 0.2780 | 0.0834 / 0.0719 / 0.0678 | 0.0543 / 0.0581 / 0.0602 | 0.1322 / 0.1131 / 0.1084 |
| mig_tf | 0.4644 / 0.3925 / 0.3143 | 0.1327 / 0.1046 / 0.0848 | 0.0723 / 0.0699 / 0.0662 | 0.2058 / 0.2070 / 0.1890 |
| mig_tf-buy | 0.4631 / 0.3921 / 0.3203 | 0.1064 / 0.0936 / 0.0814 | 0.0585 / 0.0508 / 0.0557 | 0.1956 / 0.1917 / 0.1773 |
| graph-buy | 0.2727 / 0.1423 / 0.0880 | 0.1118 / 0.0519 / 0.0222 | 0.0611 / 0.0581 / 0.0595 | 0.2358 / 0.1994 / 0.1566 |
| graph-mixed | 0.3279 / 0.1921 / 0.1202 | 0.2142 / 0.1927 / 0.1741 | 0.1185 / 0.1084 / 0.0903 | 0.2510 / 0.2279 / 0.1980 |
| graph-tower-fixed | 0.5128 / 0.4879 / 0.4590 | 0.2603 / 0.2535 / 0.2037 | 0.2108 / 0.1943 / 0.1933 | 0.2645 / 0.2677 / 0.2651 |
| adapter-fixed | 0.5021 / 0.4833 / 0.4489 | 0.2013 / 0.1848 / 0.1649 | 0.1769 / 0.1729 / 0.1695 | 0.2557 / 0.2545 / 0.2532 |
| hybrid-equal | 0.5423 / 0.5275 / 0.5067 | 0.2814 / 0.2652 / 0.2438 | 0.2202 / 0.2164 / 0.2228 | 0.2736 / 0.2705 / 0.2671 |
| catalog-only-val | 0.5268 / 0.5121 / 0.4919 | 0.2706 / 0.2476 / 0.2483 | 0.2042 / 0.2111 / 0.2067 | 0.2777 / 0.2784 / 0.2773 |
| hybrid-val | 0.5451 / 0.5299 / 0.5066 | 0.2681 / 0.2470 / 0.2261 | 0.2270 / 0.2267 / 0.2350 | 0.2774 / 0.2759 / 0.2741 |

For the baseline methods on Amazon, Electronics and Retailrocket, this table reuses the original test runs. The fixed-budget graph tower, adapter and equal-weight hybrid are separate from the previously published tuned variants. `hybrid-val` and `catalog-only-val` share a new validation-only weight-selection procedure across all four catalogs.

## Personalization

| Domain | BUY fraction | Queries | Tucker 3D NDCG@10 | Tucker 4D NDCG@10 |
|---|---:|---:|---:|---:|
| cosmetics-3000 | 100% | 34632 | 0.2042 | 0.0642 |
| cosmetics-3000 | 50% | 34632 | 0.1929 | 0.0659 |
| cosmetics-3000 | 25% | 34632 | 0.1556 | 0.0679 |
| cosmetics-1500 | 100% | 20474 | 0.1988 | 0.0608 |
| cosmetics-1500 | 50% | 20474 | 0.1822 | 0.0628 |
| cosmetics-1500 | 25% | 20474 | 0.1423 | 0.0708 |
| electronics | 100% | 62 | 0.1563 | 0.0932 |
| electronics | 50% | 62 | 0.1329 | 0.0928 |
| electronics | 25% | 62 | 0.0674 | 0.0740 |
| retailrocket | 100% | 150 | 0.0794 | 0.0793 |
| retailrocket | 50% | 150 | 0.0731 | 0.0867 |
| retailrocket | 25% | 150 | 0.0599 | 0.0820 |

Amazon contains no user axis. `personalization.csv` records the full metrics and `paired_intervals.csv` gives the paired differences. Electronics and Retailrocket have very small personalized test populations, so inspect the cluster counts and intervals before generalizing.

## Protocol and reproduction

- BUY fractions use mask seed 1729 and model seeds 42–44. The deterministic published popularity baseline uses one ranking. The archived per-seed runs preserve the backend and protocol by series.
- Preparation of `data/controlled/{amazon,electronics,retailrocket,cosmetics}` follows the repository’s [controlled study instructions](../../../scripts/neural_validation/README.md#controlled-study-across-architectures). Catalog fingerprints and counts are recorded in `benchmarks.json`.
- Run the factor, neural and personalized comparisons through `scripts/neural_validation/run_study.py` with the relevant dataset, models, fractions and seeds. See `scripts/neural_validation/full_matrix/` for the extra pair preparation, HOSVD control, validation blending and verification scripts. Launch the Python scripts from the repository root with `PYTHONPATH=src:scripts/neural_validation`.
- The two Cosmetics cohorts use a temporal split reconstructed from the five source CSVs with `scripts/prepare_cosmetics_temporal.py --max-users 3000`, then the frozen exporter `scripts/neural_validation/prepare_temporal.py` with `--max-users 3000` and `1500`. The 3,000-user catalog is also used in the retrieval table.
