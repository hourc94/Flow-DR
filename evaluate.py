"""Evaluate binary drug-disease association predictions."""

import argparse
import csv
import math
from pathlib import Path


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"label", "score"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected CSV columns 'label' and 'score'.")
        labels, scores = [], []
        for row in reader:
            try:
                label, score = float(row["label"]), float(row["score"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid label or score at CSV line {reader.line_num}.") from error
            labels.append(label)
            scores.append(score)
    return labels, scores


def report_metrics(labels, scores):
    try:
        from sklearn.metrics import (
            auc, average_precision_score, precision_recall_curve, roc_auc_score,
        )
    except ImportError as error:
        raise SystemExit("Install dependencies with: python -m pip install -r requirements.txt") from error

    if set(labels) != {0, 1}:
        raise ValueError("Labels must be binary, with at least one example of each class.")
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("Prediction scores must be finite.")

    precision, recall, _ = precision_recall_curve(labels, scores)
    print(f"AUROC          {roc_auc_score(labels, scores):.6f}")
    print(f"AUPR (AP)      {average_precision_score(labels, scores):.6f}")
    print(f"PR trapezoid   {auc(recall, precision):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run on four synthetic predictions.")
    score = commands.add_parser("score", help="Evaluate a CSV with label and score columns.")
    score.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            print("Synthetic demo")
            report_metrics([1, 0, 1, 0], [0.9, 0.6, 0.4, 0.1])
        else:
            report_metrics(*read_predictions(args.csv_path))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
