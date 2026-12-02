"""Train and test the public baseline or a local FlowDR model."""

import argparse
from pathlib import Path

import baseline
from evaluate import report_metrics
import flowdr_backend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    demo = commands.add_parser("demo", help="Train and test on the synthetic example split.")
    demo.add_argument("--output", type=Path, default=Path("runs/demo"))
    pairwise = commands.add_parser("baseline", help="Train and test on separate pair CSVs.")
    pairwise.add_argument("--pairs", type=Path, required=True, help="Training pairs CSV.")
    pairwise.add_argument("--test-pairs", type=Path, required=True, help="Held-out pairs CSV.")
    pairwise.add_argument("--output", type=Path, default=Path("runs/baseline"))
    flowdr = commands.add_parser("flowdr", help="Train and test with a local FlowDR core.")
    flowdr_backend.add_arguments(flowdr)
    flowdr.add_argument("--output", type=Path, default=Path("runs/flowdr"))
    flowdr.add_argument("--smoke", action="store_true", help="Run two epochs on the first fold.")
    args = parser.parse_args()
    try:
        if args.mode == "flowdr":
            flowdr_backend.run(args)
            return

        demo = args.mode == "demo"
        if demo:
            train_pairs, test_pairs = baseline.demo_split()
        else:
            train_pairs = baseline.read_pairs(args.pairs)
            test_pairs = baseline.read_pairs(args.test_pairs)
        baseline.train(train_pairs, args.output, demo)
        report_metrics(*baseline.predict(test_pairs, args.output, demo))
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
