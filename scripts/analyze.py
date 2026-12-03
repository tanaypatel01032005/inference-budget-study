#!/usr/bin/env python3
"""Run full analysis: confidence intervals, marginal gains, and plots.

Usage:
    python scripts/analyze.py
    python scripts/analyze.py --model qwen25-7b
    python scripts/analyze.py --all-models
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.inference_budget.config import load_config, resolve_path
from src.inference_budget.evaluation import compute_accuracy
from src.inference_budget.analysis import (
    bootstrap_accuracy_ci,
    compute_marginal_gains,
    create_accuracy_plot,
    create_marginal_gain_plot,
    create_budget_tradeoff_plot,
    create_multi_model_comparison_plot,
    create_multi_model_marginal_gain_plot,
    generate_summary_json,
)


def analyze_one(long_path: Path, config: dict, model_name: Optional[str] = None):
    """Run CIs, marginal gains, plots, and JSON/CSV outputs for one run."""
    analysis_config = config.get("analysis", {})
    prefix = f"{model_name}_" if model_name else ""

    long_df = pd.read_csv(long_path)
    print(f"Loaded {len(long_df)} evaluation records from {long_path}")

    summary = compute_accuracy(long_df)
    print("\nAccuracy Summary:")
    print(summary.to_string(index=False))

    budgets = config["experiment"]["inference_budgets"]
    n_bootstrap = analysis_config.get("bootstrap_samples", 10000)
    confidence = analysis_config.get("confidence_level", 0.95)
    bootstrap_seed = analysis_config.get("bootstrap_seed", 42)

    print(f"\nComputing {confidence*100:.0f}% confidence intervals ({n_bootstrap} bootstrap samples)...")
    ci_data = {}
    for n in budgets:
        acc, lower, upper = bootstrap_accuracy_ci(
            long_df, n,
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=bootstrap_seed,
        )
        ci_data[n] = (acc, lower, upper)
        print(f"  N={n:>2}: {acc:.4f} [{lower:.4f}, {upper:.4f}]")

    gains = compute_marginal_gains(summary)
    print("\nMarginal Gains:")
    print(gains.to_string(index=False))

    figures_dir = resolve_path(config["paths"]["figures"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating plots...")
    create_accuracy_plot(
        summary, ci_data,
        output_path=figures_dir / f"{prefix}accuracy_vs_generations.png",
    )
    create_marginal_gain_plot(
        gains,
        output_path=figures_dir / f"{prefix}marginal_gain.png",
    )
    create_budget_tradeoff_plot(
        summary, ci_data,
        output_path=figures_dir / f"{prefix}accuracy_vs_budget.png",
    )

    analysis_dir = resolve_path(config["paths"]["results_analysis"])
    analysis_dir.mkdir(parents=True, exist_ok=True)
    summary_with_ci = summary.copy()
    summary_with_ci["ci_lower"] = [ci_data[n][1] for n in summary_with_ci["N"]]
    summary_with_ci["ci_upper"] = [ci_data[n][2] for n in summary_with_ci["N"]]
    summary_with_ci.to_csv(analysis_dir / f"{prefix}summary.csv", index=False)
    gains.to_csv(analysis_dir / f"{prefix}marginal_gains.csv", index=False)

    generate_summary_json(
        summary, gains, ci_data,
        output_path=analysis_dir / f"{prefix}summary.json",
    )

    return summary_with_ci, gains, ci_data


def main():
    parser = argparse.ArgumentParser(
        description="Run full analysis: confidence intervals, marginal gains, and plots."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Analyze a specific model from config.yaml.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Analyze all evaluated models and generate multi-model comparison plots.",
    )
    args = parser.parse_args()

    config = load_config()
    final_dir = resolve_path(config["paths"]["results_final"]).parent

    if args.all_models:
        model_results = {}
        model_gains = {}
        combined_rows = []
        multi_json = {}

        for entry in config.get("models", []):
            name = entry["name"]
            long_path = final_dir / f"{name}_evaluation_long.csv"
            if not long_path.exists():
                print(f"Skipping {name}: {long_path} not found")
                continue

            print(f"\n{'='*60}\nAnalyzing {name} ({entry.get('repo_id', '')})\n{'='*60}")
            summary_ci, gains, ci_data = analyze_one(long_path, config, model_name=name)
            label = f"{name} ({entry.get('params', '')})".strip()
            model_results[label] = (summary_ci, ci_data)
            model_gains[name] = gains

            df_copy = summary_ci.copy()
            df_copy.insert(0, "model", name)
            df_copy.insert(1, "family", entry.get("family", ""))
            df_copy.insert(2, "params", entry.get("params", ""))
            combined_rows.append(df_copy)
            multi_json[name] = {
                "repo_id": entry.get("repo_id", ""),
                "family": entry.get("family", ""),
                "params": entry.get("params", ""),
                "summary": summary_ci.to_dict(orient="records"),
            }

        if not model_results:
            print("ERROR: No evaluated models found. Run: python scripts/evaluate.py --all-models")
            sys.exit(1)

        figures_dir = resolve_path(config["paths"]["figures"])
        analysis_dir = resolve_path(config["paths"]["results_analysis"])
        create_multi_model_comparison_plot(
            model_results,
            output_path=figures_dir / "multi_model_comparison.png",
        )
        create_multi_model_marginal_gain_plot(
            model_gains,
            output_path=figures_dir / "multi_model_marginal_gain.png",
        )

        combined_df = pd.concat(combined_rows, ignore_index=True)
        combined_df.to_csv(analysis_dir / "multi_model_summary.csv", index=False)
        with open(analysis_dir / "multi_model_summary.json", "w", encoding="utf-8") as f:
            json.dump(multi_json, f, indent=2)

        print(f"\nMulti-model analysis complete! Figures: {figures_dir}, Summary: {analysis_dir}")
        return

    prefix = f"{args.model}_" if args.model else ""
    long_path = final_dir / f"{prefix}evaluation_long.csv"
    if not long_path.exists():
        print(f"ERROR: Evaluation results not found: {long_path}")
        print(f"Run: python scripts/evaluate.py{' --model ' + args.model if args.model else ''}")
        sys.exit(1)

    analyze_one(long_path, config, model_name=args.model)

    print("\nAnalysis complete!")
    print(f"  Figures: {resolve_path(config['paths']['figures'])}")
    print(f"  Summary: {resolve_path(config['paths']['results_analysis'])}")


if __name__ == "__main__":
    main()
