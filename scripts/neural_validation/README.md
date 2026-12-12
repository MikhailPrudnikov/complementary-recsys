# Neural validation experiments

These are the expanded validation experiments on Amazon Musical Instruments and REES46 Electronics. The Amazon test study in the repository root uses a different catalog and protocol. The CSV here records the original settings and validation metrics for each of 97 runs, including popularity controls and sensitivity checks. Each row names its dataset, random seed and benchmark fingerprint. Each reported neural score uses the checkpoint selected by validation NDCG@10. The test option is disabled in the replay command.

## Environment and raw inputs

From this directory, use Python 3.12. The original environment used Python 3.12.14, NumPy 2.5.5, pandas 3.1.1 and PyTorch 2.15.0 on Apple MPS. CPU and CUDA use the same protocol; small ranking differences across backends are possible.

```bash
python -m pip install numpy==2.5.5 pandas==3.1.1 torch==2.15.0
python -m recsys.prepare --raw data/raw/meta_Musical_Instruments.json.gz \
  --output data/amazon-expanded-v2 --max-items 100000 --max-vocab 32000
```

The Amazon command downloads [the original metadata](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Musical_Instruments.json.gz) if the file is absent. Download the [REES46 Electronics event file](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store), then pass its CSV or its single-file ZIP to both preparation commands. The ZIP used in the study had SHA-256 `f85ec03b665a10211fc99c85a0b1ab1f7d437fde3352c581ae395630647b7ea6`.

```bash
python prepare_electronics.py --raw data/raw/electronics.zip --output data/electronics-expanded-v2
python prepare_electronics.py --raw data/raw/electronics.zip --output data/electronics-id-v2 --item-id
```

## Reproduce the table

```bash
python replay.py --data-root data --output runs/example --dataset electronics-id-v2 --run mixed-0.25-42
python replay.py --data-root data --output runs/full
```

Use a fresh output path. Add `--device mps` to select the original backend explicitly. The runner checks the SHA-256 of each prepared benchmark. Take the mean of `validation.json` values over the matching training seeds (42, 43, 44) for each model and purchase fraction. Popularity uses one deterministic ranking; Pretrain and Transformer on expanded catalogs use seed 42 only. Validation NDCG@10 is the checkpoint selection metric. All candidates in the target category are ranked. The fractions subsample unordered purchase pairs with a fixed order; the full training purchase mask is kept for evaluation. Electronics uses newly observed cross-category purchase pairs at validation. The ID variant assigns a token to each item present in a training edge; all other items share an unknown token.

For the paired source-level bootstrap interval on the change in the Shared advantage, run `python sparsity_interval.py runs/full/electronics-id-v2` after replay.

For the three-domain train-only sampling study, see the [controlled test results and replay instructions](../../docs/results/controlled-buy-view/README.md).

## Controlled study across architectures

Run from the repository root. The following commands use the project's raw files and seed-42
time splits. Each preparation command expects a fresh destination. The first three catalogs
follow the published controlled protocol. Cosmetics uses up to 3,000 users selected by distinct
training purchase groups. The temporal exporter retains up to 20,000 items by training BUY
degree, then categories with at least 20 items. It assigns categories by training frequency,
expands both directions, and keeps novel cross-category purchases for evaluation.

```bash
python scripts/neural_validation/recsys/prepare.py --raw ../data/raw/amazon/meta_Musical_Instruments.json.gz --output data/controlled/amazon --max-items 100000 --max-vocab 32000
python scripts/neural_validation/prepare_electronics.py --raw ../data/raw/rees46_electronics/events.csv --item-id --output data/controlled/electronics
python scripts/neural_validation/prepare_retailrocket.py --events ../data/raw/retailrocket/events.csv --properties ../data/raw/retailrocket/item_properties_part1.csv ../data/raw/retailrocket/item_properties_part2.csv --output data/controlled/retailrocket
python scripts/neural_validation/prepare_temporal.py --dataset cosmetics --split ../data/splits/seed_42/rees46_cosmetics --output data/controlled/cosmetics
python scripts/neural_validation/prepare_temporal.py --dataset electronics --split ../data/splits/seed_42/rees46_electronics --output data/controlled/electronics-users
python scripts/neural_validation/prepare_temporal.py --dataset retailrocket --split ../data/splits/seed_42/retailrocket --output data/controlled/retailrocket-users
```

Run the full matrix with schedule, category and shuffled-view controls, or select a subset.

```bash
python scripts/neural_validation/run_study.py --output runs/controlled-study --controls
python scripts/neural_validation/run_study.py --datasets electronics --models buy mixed shared pretrain tucker tucker-buy popular --fractions 0.25 --seeds 42 --output runs/controlled-study
python scripts/neural_validation/run_study.py --datasets cosmetics --models tucker3d tucker4d --output runs/controlled-study
```

Use `--help` for model names, `--data-root` for another catalog directory and `--device`
for CPU, CUDA or MPS. Use a separate output directory for a different budget, device or
mask seed. A repeated command reuses completed runs. The default fractions are 1, 0.5
and 0.25, with seeds 42–44 and mask seed 1729. Use `--steps 1` for a smoke test only.

- Retrieval uses the same fixed catalog and candidate masks across models. BUY batches
  and category-matched negatives use the visible subset. VIEW batches use a separate stream.
  Temporal test masks also remove validation purchases. MostPopular and graph paths are
  deterministic. Repeating them across seeds enables paired comparisons.
- Tensor models reuse the ranks and view weights in `configs/amazon_train_only.json`
  with a default view weight of 0.3 when unspecified. The learning rate is 0.01.
  The gradient models use 64 positives and 8 negatives per positive for 3,000 steps
  on Amazon and 1,200 elsewhere. MIG-TF and Pretrain each train two stages.
  HOSVD and graph paths use all visible edges directly.
- The adapter and equal-weight hybrid use the Mixed checkpoint from the same run.
  The hybrid averages standardized neural, popularity and graph-context scores.
  Graph Tower uses 360 steps on Amazon and 120 elsewhere. The adapter uses 350 and 100.
  Follow-up times cover the extra stage and ranking. Original validation-tuned recipes
  remain available in `eval_hybrid.py` and `replay_followup.py`.
- Personalization compares rank-16 Tucker 3D and 4D on identical user-tagged batches.
  For each sampled directed pair the exporter supplies the observed users, from which
  one is drawn uniformly. Both models rank only queries from users with a visible train
  edge. Coverage counts eligible user edges among novel catalog user edges. The Electronics
  and Retailrocket personalization catalogs are separate from their retrieval catalogs.
  Compare 3D against 4D within the same dataset and fraction.
- `test_runs.csv` records individual runs, `test_summary.csv` reports means, sample
  standard deviations and median costs, and `paired_deltas.csv` records matched metric
  differences (model minus reference). Check the number of runs before interpreting
  partial results. The fixed test sets have already been inspected in earlier comparisons.
