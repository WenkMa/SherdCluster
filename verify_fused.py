"""Rebuild the selected partition and budget curve for the H690 fused descriptor."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from evaluate import evaluate_partition, read_pairs, write_csv

ROOT = Path(__file__).resolve().parent


def run(script, *arguments):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expect", choices=("paper", "independent"),
                        help="Check the four reported values against this checkpoint")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    partition = args.output / "clusters"
    budget = args.output / "budget"
    run("cluster.py", "--features", args.features, "--k", 3, "--eta", 0.60,
        "--rho", 0.55, "--output", partition, "--device", args.device)
    pairs = read_pairs(ROOT / "data/reference_pairs.csv")
    metrics, outcomes = evaluate_partition(partition / "assignments.csv", pairs)
    write_csv(args.output / "reference_pair_outcomes.csv", outcomes)
    run("budget.py", "--fused", args.features, "--output", budget, "--device", args.device)
    curve = json.loads((budget / "metrics.json").read_text())["fused"]
    row = {"nAUC": round(curve["nAUC"], 4),
           "retained_pairs": metrics["retained_pairs"],
           "potential_trials": metrics["intra_cluster_pairs"],
           "max_cluster_size": metrics["max_cluster_size"]}
    (args.output / "table_row.json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2), flush=True)
    if args.expect:
        expected = json.loads((ROOT / "reference/table_rows.json").read_text())[args.expect]
        if row != expected:
            raise SystemExit(f"Observed values differ from {args.expect}. Expected {expected}.")


if __name__ == "__main__":
    main()
