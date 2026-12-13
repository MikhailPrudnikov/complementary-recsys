# Full complementary recommendation benchmark

Evaluators and data preparation are based on `16a8e2479584b03e384dda232873da0e8e8bfec7`. Aggregate quality is reported for the frozen test catalog in each data domain. Do not compare latency across different devices.

## Retrieval

Each cell contains NDCG@10 for 100% / 50% / 25% of the training purchase pairs. See `retrieval.csv` for Recall@10, HitRate@10, variation across seeds, test query counts and timing fields where recorded.

| Model | Amazon | Electronics | Retailrocket | Cosmetics |
|---|---:|---:|---:|---:|
| popular | 0.4796 / 0.4724 / 0.4572 | 0.2672 / 0.2645 / 0.2377 | 0.1619 / 0.1528 / 0.1451 | 0.2885 / 0.2859 / 0.2858 |
| buy | 0.4586 / 0.4406 / 0.4104 | 0.1852 / 0.1782 / 0.1578 | 0.1628 / 0.1418 / 0.1333 | 0.2391 / 0.2380 / 0.2336 |
| mixed | 0.4709 / 0.4575 / 0.4358 | 0.2271 / 0.2157 / 0.1871 | 0.1854 / 0.1787 / 0.1859 | 0.2493 / 0.2492 / 0.2458 |
| shared | 0.4628 / 0.4492 / 0.4185 | 0.1890 / 0.1852 / 0.1663 | 0.1688 / 0.1439 / 0.1431 | 0.2477 / 0.2489 / 0.2448 |
| pretrain | 0.4861 / 0.4659 / 0.4364 | 0.2045 / 0.1862 / 0.1628 | 0.1458 / 0.1386 / 0.1237 | 0.2705 / 0.2673 / 0.2661 |
| transformer | 0.4286 / 0.4204 / 0.4118 | 0.2389 / 0.2188 / 0.2170 | 0.1492 / 0.1476 / 0.1510 | 0.2460 / 0.2463 / 0.2398 |
| tucker | 0.4489 / 0.3821 / 0.3041 | 0.1294 / 0.1001 / 0.0809 | 0.0678 / 0.0618 / 0.0633 | 0.1750 / 0.1634 / 0.1555 |
| tucker-buy | 0.4494 / 0.3804 / 0.3110 | 0.1027 / 0.0928 / 0.0817 | 0.0564 / 0.0493 / 0.0534 | 0.1546 / 0.1447 / 0.1356 |
| hosvd | 0.4672 / 0.3915 / 0.3548 | 0.2502 / 0.2498 / 0.2548 | 0.2035 / 0.2042 / 0.2009 | 0.2624 / 0.2749 / 0.2608 |
| hosvd-buy | 0.4925 / 0.4026 / 0.3096 | 0.0949 / 0.0803 / 0.0599 | 0.0747 / 0.0660 / 0.0637 | 0.2411 / 0.2178 / 0.2067 |
| distmult | 0.4538 / 0.3757 / 0.2872 | 0.0699 / 0.0514 / 0.0316 | 0.0582 / 0.0545 / 0.0588 | 0.1349 / 0.1216 / 0.1077 |
| distmult-buy | 0.4528 / 0.3678 / 0.2808 | 0.0699 / 0.0564 / 0.0408 | 0.0546 / 0.0496 / 0.0551 | 0.1254 / 0.1111 / 0.1038 |
| cp | 0.4638 / 0.3728 / 0.2806 | 0.1558 / 0.1440 / 0.1340 | 0.0744 / 0.0672 / 0.0692 | 0.1999 / 0.1901 / 0.1674 |
| cp-buy | 0.4592 / 0.3667 / 0.2668 | 0.1483 / 0.1342 / 0.1145 | 0.0676 / 0.0606 / 0.0617 | 0.1683 / 0.1650 / 0.1453 |
| complex | 0.4555 / 0.3754 / 0.2845 | 0.1055 / 0.0850 / 0.0665 | 0.0606 / 0.0612 / 0.0658 | 0.1316 / 0.1100 / 0.1108 |
| complex-buy | 0.4597 / 0.3703 / 0.2780 | 0.0834 / 0.0719 / 0.0678 | 0.0543 / 0.0581 / 0.0602 | 0.1192 / 0.1071 / 0.1003 |
| mig_tf | 0.4644 / 0.3925 / 0.3143 | 0.1327 / 0.1046 / 0.0848 | 0.0723 / 0.0699 / 0.0662 | 0.2010 / 0.1905 / 0.1855 |
| mig_tf-buy | 0.4631 / 0.3921 / 0.3203 | 0.1064 / 0.0936 / 0.0814 | 0.0585 / 0.0508 / 0.0557 | 0.1832 / 0.1764 / 0.1699 |
| graph-buy | 0.2727 / 0.1423 / 0.0880 | 0.1118 / 0.0519 / 0.0222 | 0.0611 / 0.0581 / 0.0595 | 0.2541 / 0.2173 / 0.1755 |
| graph-mixed | 0.3279 / 0.1921 / 0.1202 | 0.2142 / 0.1927 / 0.1741 | 0.1185 / 0.1084 / 0.0903 | 0.2650 / 0.2430 / 0.2135 |
| graph-tower-fixed | 0.5128 / 0.4879 / 0.4590 | 0.2603 / 0.2535 / 0.2037 | 0.2108 / 0.1943 / 0.1933 | 0.2690 / 0.2677 / 0.2665 |
| adapter-fixed | 0.5021 / 0.4833 / 0.4489 | 0.2013 / 0.1848 / 0.1649 | 0.1769 / 0.1729 / 0.1695 | 0.2607 / 0.2585 / 0.2571 |
| hybrid-equal | 0.5423 / 0.5275 / 0.5067 | 0.2814 / 0.2652 / 0.2438 | 0.2202 / 0.2164 / 0.2228 | 0.2825 / 0.2802 / 0.2762 |
| catalog-only-val | 0.5268 / 0.5121 / 0.4919 | 0.2706 / 0.2476 / 0.2483 | 0.2042 / 0.2111 / 0.2067 | 0.2885 / 0.2859 / 0.2858 |
| hybrid-val | 0.5451 / 0.5299 / 0.5066 | 0.2681 / 0.2470 / 0.2261 | 0.2270 / 0.2267 / 0.2350 | 0.2868 / 0.2857 / 0.2832 |

For the baseline methods on Amazon, Electronics and Retailrocket, this table reuses the original test runs. The fixed-budget graph tower, adapter and equal-weight hybrid are separate from the previously published tuned variants. `hybrid-val` and `catalog-only-val` share a new validation-only weight-selection procedure across all four catalogs.

## Personalization

| Domain | BUY fraction | Queries | Tucker 3D NDCG@10 | Tucker 4D NDCG@10 |
|---|---:|---:|---:|---:|
| cosmetics-3000 | 100% | 46709 | 0.1728 | 0.0710 |
| cosmetics-3000 | 50% | 46709 | 0.1326 | 0.0715 |
| cosmetics-3000 | 25% | 46709 | 0.1279 | 0.0726 |
| cosmetics-1500 | 100% | 28234 | 0.1719 | 0.0746 |
| cosmetics-1500 | 50% | 28234 | 0.1858 | 0.0749 |
| cosmetics-1500 | 25% | 28234 | 0.1633 | 0.0781 |
| electronics | 100% | 42 | 0.1661 | 0.1204 |
| electronics | 50% | 42 | 0.1318 | 0.1220 |
| electronics | 25% | 42 | 0.0856 | 0.1174 |
| retailrocket | 100% | 30 | 0.0804 | 0.0811 |
| retailrocket | 50% | 30 | 0.0607 | 0.1087 |
| retailrocket | 25% | 30 | 0.1870 | 0.0807 |

Amazon contains no user axis. `personalization.csv` records the full metrics and `paired_intervals.csv` gives the paired differences. Electronics and Retailrocket have very small personalized test populations, so inspect the cluster counts and intervals before generalizing.

## Protocol and reproduction

- BUY fractions use mask seed 1729 and model seeds 42–44. The deterministic published popularity baseline uses one ranking. The archived per-seed runs preserve the backend and protocol by series.
- Preparation of `data/controlled/{amazon,electronics,retailrocket,cosmetics}` follows the repository’s [controlled study instructions](../../../scripts/neural_validation/README.md#controlled-study-across-architectures). Catalog fingerprints and counts are recorded in `benchmarks.json`.
- Run the factor, neural and personalized comparisons through `scripts/neural_validation/run_study.py` with the relevant dataset, models, fractions and seeds. See `scripts/neural_validation/full_matrix/` for the extra pair preparation, HOSVD control, validation blending and verification scripts. Launch the Python scripts from the repository root with `PYTHONPATH=src:scripts/neural_validation`.
- Recreate the temporal `seed_42` splits by running `datasets/dataset_preparation.ipynb` and `datasets/dataset_splitting.ipynb`. Use `scripts/neural_validation/prepare_temporal.py` directly on these splits for Cosmetics and the Electronics and Retailrocket personalization catalogs. The item cap is 20,000 before category filtering. Use Cosmetics cohorts of 3,000 and 1,500 users on the same original split. The 3,000-user benchmark is also the Cosmetics retrieval catalog. Fingerprints for the input splits are listed in `benchmarks.json`.
