"""Check the gate validation decision from a seven-row experiment table."""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "docs/results/gate-validation.csv"
STRENGTHS = tuple(map(Decimal, ("0.5", "1", "2")))
METRICS = ("y_psnr_db", "lpips", "reliable_error_ratio")


def read_results(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        table = {}
        if Path(path).suffix.lower() == ".json":
            methods = {"baseline": "Original gate", "filter": "Filtering", "cross": "Cross-estimate"}
            rows = [dict(mask_estimator=methods[r["method"]], y_psnr_db=r["psnr"], lpips=r["lpips"],
                         reliable_error_ratio=1 if r["method"] == "baseline" else r["preservation_ratio"],
                         **{"lambda": r["lambda"]}) for r in json.load(source, parse_float=Decimal)]
        else:
            rows = csv.DictReader(source)
        for row in rows:
            key = row["mask_estimator"].strip(), Decimal(row["lambda"])
            metrics = tuple(Decimal(row[name]) for name in METRICS)
            if key in table or not all(x.is_finite() for x in metrics):
                raise ValueError(f"Duplicate setting or non-finite metric at {key}")
            table[key] = metrics
    expected = {("Original gate", Decimal(0))}
    expected.update((estimator, strength) for estimator in ("Filtering", "Cross-estimate") for strength in STRENGTHS)
    if table.keys() != expected:
        raise ValueError(f"Missing or unexpected experiment settings: {table.keys() ^ expected}")
    return table


def evaluate(table):
    baseline = table[("Original gate", Decimal(0))]
    positives = {}
    for key, (psnr, lpips, ratio) in table.items():
        if key[1] > 0:
            passed = psnr >= baseline[0] - Decimal("0.05") and lpips <= baseline[1] + Decimal("0.002")
            positives[key] = (passed, ratio)
    eligible = [k for k, (passed, _) in positives.items() if passed]
    best_positive = min(positives, key=lambda k: (positives[k][1], k))
    return eligible, best_positive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path, nargs="?", default=REFERENCE, help="Gate output validation_metrics.json or a CSV like docs/results/gate-validation.csv")
    a = p.parse_args()
    reference, measured = read_results(REFERENCE), read_results(a.table)
    eligible, best = evaluate(measured)
    print("Input table:", a.table)
    print(f"{len(eligible)} of 6 positive settings pass the fidelity rule.")
    print(f"Lowest reliable-area error ratio among positive settings: {best[0]}, lambda={best[1]}.")
    if a.table.resolve() == REFERENCE.resolve():
        print("These are archived slide values. No inference was run.")
    else:
        print("Largest absolute difference from the rounded slide values:")
        for idx, metric in enumerate(METRICS):
            print(f"  {metric}: {max(abs(measured[k][idx] - v[idx]) for k, v in reference.items())}")


if __name__ == "__main__":
    main()
