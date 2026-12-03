#!/usr/bin/env python3
"""Run evaluation on Sheshnag or Hugging Face results.

Usage:
    python scripts/evaluate.py [--results-file PATH]
    python scripts/evaluate.py --model qwen25-7b
    python scripts/evaluate.py --all-models
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference_budget.config import apply_benchmark_config, load_config, resolve_path
from src.inference_budget.dataset import load_processed_dataset
from src.inference_budget.evaluation import (
    parse_sheshnag_results,
    run_evaluation,
    compute_accuracy,
    compute_token_summary,
    IncompleteResultsError,
)


def evaluate_one(
    results_path: Path,
    dataset: pd.DataFrame,
    config: dict,
    model_name: Optional[str] = None,
    allow_incomplete: bool = False,
) -> pd.DataFrame:
    """Parse, evaluate, and save outputs for a single results JSONL file."""
    print(f"\nParsing results from {results_path}...")
    generations = parse_sheshnag_results(results_path, config)

    prefix = f"{model_name}_" if model_name else ""
    parsed_default = resolve_path(config["paths"]["results_parsed"])
    parsed_path = parsed_default.parent / f"{prefix}{parsed_default.name}"
    parsed_path.parent.mkdir(parents=True, exist_ok=True)
    generations.to_csv(parsed_path, index=False)
    print(f"Saved parsed generations to {parsed_path}")

    total_gens = len(generations)
    successful = int(generations["parse_success"].sum()) if total_gens else 0
    print("\nParsing stats:")
    print(f"  Total generations: {total_gens}")
    if total_gens:
        print(f"  Successfully parsed: {successful} ({successful/total_gens*100:.1f}%)")
        print(f"  Unparseable: {total_gens - successful} ({(total_gens-successful)/total_gens*100:.1f}%)")

    n_orderings = int(config["experiment"].get("n_orderings", 1))
    print(f"\nRunning evaluation (orderings={n_orderings})...")
    wide_df, long_df = run_evaluation(
        generations, dataset, config, allow_incomplete=allow_incomplete
    )

    final_default = resolve_path(config["paths"]["results_final"])
    final_path = final_default.parent / f"{prefix}{final_default.name}"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    wide_df.to_csv(final_path, index=False)

    long_path = final_default.parent / f"{prefix}evaluation_long.csv"
    long_df.to_csv(long_path, index=False)

    print("Saved evaluation results:")
    print(f"  Wide format: {final_path}")
    print(f"  Long format: {long_path}")

    summary = compute_accuracy(long_df)
    token_summary = compute_token_summary(long_df)
    if not token_summary.empty:
        summary = summary.merge(token_summary, on="N", how="left")

    header = f"ACCURACY RESULTS ({model_name})" if model_name else "ACCURACY RESULTS"
    print(f"\n{'='*50}")
    print(header)
    print(f"{'='*50}")
    print(f"{'N':>5} | {'Correct':>8} | {'Total':>6} | {'Accuracy':>10}")
    print(f"{'-'*5}-+-{'-'*8}-+-{'-'*6}-+-{'-'*10}")
    for _, row in summary.iterrows():
        corr_str = f"{row['correct']:>8.2f}" if n_orderings > 1 else f"{int(round(row['correct'])):>8d}"
        print(
            f"{int(row['N']):>5} | {corr_str} | "
            f"{int(row['total']):>6} | {row['accuracy']:>9.2%}"
        )
    print(f"{'='*50}")

    analysis_dir = resolve_path(config["paths"]["results_analysis"])
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_path = analysis_dir / f"{prefix}summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation on Sheshnag or Hugging Face results."
    )
    parser.add_argument(
        "--results-file",
        type=str,
        default=None,
        help="Path to raw results JSONL file.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name from config.yaml (reads results/raw/<model>_results.jsonl).",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Evaluate all configured models whose raw results JSONL exists.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="gsm8k",
        help="Benchmark key from config.yaml (default: gsm8k; e.g. math500).",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        default=False,
        help="Allow incomplete results instead of raising IncompleteResultsError.",
    )
    args = parser.parse_args()

    config = apply_benchmark_config(load_config(), args.benchmark)
    dataset = load_processed_dataset(config)
    print(f"Loaded {len(dataset)} questions")

    if args.all_models:
        combined = []
        raw_dir = resolve_path(config["paths"]["results_raw"]).parent
        for entry in config.get("models", []):
            name = entry["name"]
            results_path = raw_dir / f"{name}_results.jsonl"
            if not results_path.exists():
                print(f"Skipping {name}: {results_path} not found")
                continue
            try:
                summary = evaluate_one(
                    results_path, dataset, config,
                    model_name=name, allow_incomplete=args.allow_incomplete,
                )
            except IncompleteResultsError as e:
                print(f"ERROR evaluating {name}: {e}")
                sys.exit(1)
            summary = summary.copy()
            summary.insert(0, "model", name)
            combined.append(summary)

        if not combined:
            print("ERROR: No model result files found in results/raw/.")
            sys.exit(1)

        combined_df = pd.concat(combined, ignore_index=True)
        out_path = resolve_path(config["paths"]["results_analysis"]) / "multi_model_summary.csv"
        combined_df.to_csv(out_path, index=False)
        print(f"\nCombined multi-model summary saved to {out_path}")
        print("\nNext step: python scripts/analyze.py --all-models")
        return

    if args.results_file:
        results_path = Path(args.results_file)
    elif args.model:
        raw_dir = resolve_path(config["paths"]["results_raw"]).parent
        results_path = raw_dir / f"{args.model}_results.jsonl"
    else:
        results_path = resolve_path(config["paths"]["results_raw"])

    if not results_path.exists():
        print(f"ERROR: Results file not found: {results_path}")
        sys.exit(1)

    try:
        evaluate_one(
            results_path, dataset, config,
            model_name=args.model, allow_incomplete=args.allow_incomplete,
        )
    except IncompleteResultsError as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    next_flag = f" --model {args.model}" if args.model else ""
    print(f"\nNext step: python scripts/analyze.py{next_flag}")


if __name__ == "__main__":
    main()
