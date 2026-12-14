"""Export the final report comparison and recheck published hypotheses."""

import argparse
import csv
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MATRIX = ROOT / "docs/results/full-matrix"
DOMAINS = ("amazon", "electronics", "retailrocket", "cosmetics")
FRACTIONS = (1.0, 0.5, 0.25)
MAIN = (
    "popular",
    "buy",
    "mixed",
    "shared",
    "pretrain",
    "transformer",
    "tucker",
    "hosvd",
    "cp",
    "distmult",
    "complex",
    "mig_tf",
    "graph-buy",
    "graph-mixed",
    "adapter-fixed",
    "hybrid-equal",
    "hybrid-val",
)
PAIRED = tuple(
    m + "-buy" for m in ("tucker", "hosvd", "cp", "distmult", "complex", "mig_tf")
)
REPORT = MAIN + PAIRED


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def select(rows):
    selected = {}
    for row in rows:
        model = row["model"]
        if model not in REPORT:
            continue
        key = (row["dataset"], float(row["buy_fraction"]), model)
        if (
            key in selected
            or row["status"] != "complete"
            or int(row["runs"]) != int(row["expected_runs"])
        ):
            raise ValueError(f"Duplicate or incomplete result: {key}")
        if not all(isfinite(float(row[k])) for k in ("ndcg10_mean", "recall10_mean")):
            raise ValueError(f"Missing metric: {key}")
        selected[key] = row
    expected = {(d, f, m) for d in DOMAINS for f in FRACTIONS for m in REPORT}
    if set(selected) != expected:
        raise ValueError(
            f"Unexpected or missing conditions: {set(selected) ^ expected}"
        )
    for d in DOMAINS:
        counts = {int(selected[d, f, m]["queries"]) for f in FRACTIONS for m in REPORT}
        if len(counts) != 1 or min(counts) <= 0:
            raise ValueError(f"Query counts differ in {d}: {counts}")
    return selected


def claims(rows):
    def score(d, f, m, col="ndcg10_mean"):
        return float(rows[d, f, m][col])

    def wins(model, *controls, col="ndcg10_mean"):
        return sum(
            score(d, f, model, col) > max(score(d, f, c, col) for c in controls)
            for d in DOMAINS
            for f in FRACTIONS
        )

    def growth(m, ref):
        return sum(
            score(d, 0.25, m) - score(d, 0.25, ref) > score(d, 1, m) - score(d, 1, ref)
            for d in DOMAINS
        )

    return {
        "Shared > Buy-only": wins("shared", "buy"),
        "Mixed > Shared": wins("mixed", "shared"),
        "Mixed > Shared (Recall)": wins("mixed", "shared", col="recall10_mean"),
        "Shared > Pretrain": wins("shared", "pretrain"),
        "Tucker > both baselines": wins("tucker", "popular", "buy"),
        "Shared gain grows from 100% to 25% (domains)": growth("shared", "buy"),
        "Tucker gain grows from 100% to 25% (domains)": growth("tucker", "tucker-buy"),
        "Tucker within 0.01 of Shared": sum(
            abs(score(d, f, "tucker") - score(d, f, "shared")) <= 0.01
            for d in DOMAINS
            for f in FRACTIONS
        ),
        "Equal > both baselines": wins("hybrid-equal", "popular", "mixed"),
        "Val > both baselines": wins("hybrid-val", "popular", "mixed"),
        "Val > Equal": wins("hybrid-val", "hybrid-equal"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=MATRIX / "retrieval.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = select(read(args.source))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(rows.values())).keys())
        writer.writeheader()
        writer.writerows(
            rows[d, f, m] for d in DOMAINS for f in FRACTIONS for m in REPORT
        )
    for label, value in claims(rows).items():
        print(f"{label}: {value}")


if __name__ == "__main__":
    main()
