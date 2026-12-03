#!/usr/bin/env python3
"""Download and prepare the GSM8K dataset for the inference budget study.

Usage:
    python scripts/download_dataset.py [--force]

Options:
    --force    Force regeneration even if the dataset already exists.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference_budget.config import apply_benchmark_config, load_config, resolve_path
from src.inference_budget.dataset import (
    download_gsm8k,
    download_math500,
    select_questions,
    select_math500_questions,
    save_dataset,
)


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare a benchmark dataset (gsm8k or math500)."
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="gsm8k",
        help="Benchmark key from config.yaml (default: gsm8k; e.g. math500).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional override for number of sampled questions.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration even if dataset already exists.",
    )
    args = parser.parse_args()

    config = apply_benchmark_config(load_config(), args.benchmark)
    if args.sample_size is not None:
        config["dataset"]["sample_size"] = args.sample_size
    output_path = resolve_path(config["paths"]["dataset_processed"])

    if output_path.exists() and not args.force:
        print(f"Dataset already exists at {output_path}")
        print("Use --force to regenerate.")
        return

    sample_size = int(config["dataset"]["sample_size"])
    random_seed = int(config["dataset"]["random_seed"])
    bench = config["experiment"]["benchmark"]

    if bench == "math500":
        ds = download_math500()
        test_split = ds[config["dataset"].get("split", "test")]
        print(f"MATH-500 test split: {len(test_split)} questions")
        print(f"Selecting {sample_size} stratified questions with seed {random_seed}...")
        df, selected_indices = select_math500_questions(
            test_split, sample_size=sample_size, random_seed=random_seed
        )
    else:
        ds = download_gsm8k()
        test_split = ds[config["dataset"].get("split", "test")]
        print(f"GSM8K test split: {len(test_split)} questions")
        print(f"Selecting {sample_size} questions with seed {random_seed}...")
        df, selected_indices = select_questions(
            test_split, sample_size=sample_size, random_seed=random_seed
        )
    
    # Validate
    assert len(df) == sample_size, f"Expected {sample_size}, got {len(df)}"
    assert df["question_id"].nunique() == sample_size, "Duplicate question IDs"
    
    # Save
    save_dataset(df, selected_indices, config)
    
    # Update metadata with total source count
    import json
    metadata_path = resolve_path(config["paths"]["dataset_metadata"])
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    metadata["total_source_questions"] = len(test_split)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nDataset preparation complete!")
    print(f"  Questions selected: {len(df)}")
    print(f"  Output: {output_path}")
    print(f"  Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
