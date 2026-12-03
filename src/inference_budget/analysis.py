"""Analysis: confidence intervals, marginal gains, and visualization."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_config, resolve_path


def bootstrap_accuracy_ci(
    long_df: pd.DataFrame,
    n_value: int,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Calculate bootstrap confidence interval for accuracy at a given N.
    
    The experimental unit is the question (not individual generations).
    
    Args:
        long_df: Long-form evaluation results.
        n_value: The inference budget N to analyze.
        n_bootstrap: Number of bootstrap resamples.
        confidence: Confidence level (e.g., 0.95).
        seed: Random seed for reproducibility.
    
    Returns:
        Tuple of (accuracy, ci_lower, ci_upper).
    """
    subset = long_df[long_df["N"] == n_value]
    correctness = subset["correct"].values.astype(float)
    
    rng = np.random.RandomState(seed)
    n_questions = len(correctness)
    
    boot_accuracies = []
    for _ in range(n_bootstrap):
        sample = rng.choice(correctness, size=n_questions, replace=True)
        boot_accuracies.append(sample.mean())
    
    boot_accuracies = np.array(boot_accuracies)
    accuracy = correctness.mean()
    
    alpha = 1 - confidence
    ci_lower = np.percentile(boot_accuracies, 100 * alpha / 2)
    ci_upper = np.percentile(boot_accuracies, 100 * (1 - alpha / 2))
    
    return float(accuracy), float(ci_lower), float(ci_upper)


def compute_marginal_gains(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compute marginal accuracy improvement between consecutive N values.
    
    Args:
        summary_df: DataFrame with N and accuracy columns.
    
    Returns:
        DataFrame with marginal gains.
    """
    sorted_df = summary_df.sort_values("N").reset_index(drop=True)
    if len(sorted_df) < 2:
        return pd.DataFrame(columns=[
            "from_N", "to_N", "delta_accuracy",
            "additional_generations", "accuracy_gain_per_generation"
        ])
    
    gains = []
    for i in range(1, len(sorted_df)):
        current = sorted_df.iloc[i]
        previous = sorted_df.iloc[i - 1]
        delta = current["accuracy"] - previous["accuracy"]
        extra_gens = current["N"] - previous["N"]
        gain_per_gen = delta / extra_gens if extra_gens > 0 else 0
        
        gains.append({
            "from_N": int(previous["N"]),
            "to_N": int(current["N"]),
            "delta_accuracy": delta,
            "additional_generations": extra_gens,
            "accuracy_gain_per_generation": gain_per_gen,
        })
    
    return pd.DataFrame(gains)


def create_accuracy_plot(
    summary_df: pd.DataFrame,
    ci_data: Optional[Dict[int, Tuple[float, float, float]]] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Create the main accuracy vs. number of generations plot.
    
    Args:
        summary_df: DataFrame with N and accuracy columns.
        ci_data: Optional dict mapping N to (accuracy, ci_lower, ci_upper).
        output_path: Where to save the plot.
    
    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sorted_df = summary_df.sort_values("N")
    n_values = sorted_df["N"].values
    accuracies = sorted_df["accuracy"].values * 100  # Convert to percentage
    
    if ci_data:
        ci_lower = np.array([ci_data[n][1] * 100 for n in n_values])
        ci_upper = np.array([ci_data[n][2] * 100 for n in n_values])
        yerr = np.array([accuracies - ci_lower, ci_upper - accuracies])
        ax.errorbar(
            n_values, accuracies, yerr=yerr,
            fmt='o-', capsize=5, capthick=2, linewidth=2,
            markersize=8, color='#2196F3', ecolor='#90CAF9',
            label='Accuracy (95% CI)',
        )
    else:
        ax.plot(
            n_values, accuracies, 'o-',
            linewidth=2, markersize=8, color='#2196F3',
            label='Accuracy',
        )
    
    ax.set_xlabel("Number of Generations (N)", fontsize=13)
    ax.set_ylabel("Exact-Match Accuracy (%)", fontsize=13)
    ax.set_title(
        "Effect of Inference-Time Sampling on\nMathematical Reasoning Accuracy",
        fontsize=15, fontweight='bold',
    )
    ax.set_xticks(n_values)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(n_values) + 2)
    
    plt.tight_layout()
    
    if output_path is None:
        output_path = Path("results/analysis/figures/accuracy_vs_generations.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Saved accuracy plot to {output_path}")
    return output_path


def create_marginal_gain_plot(
    gains_df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> Path:
    """Create the marginal improvement plot.
    
    Args:
        gains_df: DataFrame with marginal gains.
        output_path: Where to save the plot.
    
    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if len(gains_df) == 0:
        labels = []
        deltas = np.array([])
        colors = []
    else:
        labels = [f"{int(r['from_N'])}->{int(r['to_N'])}" for _, r in gains_df.iterrows()]
        deltas = gains_df["delta_accuracy"].values * 100  # percentage points
        colors = ['#4CAF50' if d > 0 else '#F44336' for d in deltas]
    
    bars = ax.bar(labels, deltas, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_xlabel("Generation Budget Transition", fontsize=13)
    ax.set_ylabel("Accuracy Improvement (pp)", fontsize=13)
    ax.set_title("Marginal Accuracy Gain per Budget Increase", fontsize=15, fontweight='bold')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, deltas):
        y_pos = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2., y_pos,
            f'{val:+.2f}',
            ha='center', va='bottom' if y_pos >= 0 else 'top',
            fontsize=10, fontweight='bold',
        )
    
    plt.tight_layout()
    
    if output_path is None:
        output_path = Path("results/analysis/figures/marginal_gain.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Saved marginal gain plot to {output_path}")
    return output_path


def create_budget_tradeoff_plot(
    summary_df: pd.DataFrame,
    ci_data: Optional[Dict[int, Tuple[float, float, float]]] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """Create accuracy vs. generation budget (cost proxy) plot.
    
    Args:
        summary_df: DataFrame with N and accuracy columns.
        ci_data: Optional confidence interval data.
        output_path: Where to save the plot.
    
    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sorted_df = summary_df.sort_values("N")
    n_values = sorted_df["N"].values
    accuracies = sorted_df["accuracy"].values * 100
    
    # Generation budget = N * total questions
    total_questions = int(sorted_df["total"].iloc[0]) if "total" in sorted_df.columns and len(sorted_df) > 0 else 1000
    budgets = n_values * total_questions
    
    if ci_data:
        ci_lower = np.array([ci_data[n][1] * 100 for n in n_values])
        ci_upper = np.array([ci_data[n][2] * 100 for n in n_values])
        yerr = np.array([accuracies - ci_lower, ci_upper - accuracies])
        ax.errorbar(
            budgets, accuracies, yerr=yerr,
            fmt='s-', capsize=5, capthick=2, linewidth=2,
            markersize=8, color='#FF9800', ecolor='#FFE0B2',
            label='Accuracy (95% CI)',
        )
    else:
        ax.plot(
            budgets, accuracies, 's-',
            linewidth=2, markersize=8, color='#FF9800',
            label='Accuracy',
        )
    
    ax.set_xlabel(f"Total Generation Budget (across {total_questions:,} questions)", fontsize=13)
    ax.set_ylabel("Exact-Match Accuracy (%)", fontsize=13)
    ax.set_title(
        "Accuracy vs. Computational Budget\n(Quality-Cost Trade-off)",
        fontsize=15, fontweight='bold',
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add N labels at each point
    for n, budget, acc in zip(n_values, budgets, accuracies):
        ax.annotate(
            f'N={n}', (budget, acc),
            textcoords="offset points", xytext=(10, 10),
            fontsize=9, fontweight='bold',
        )
    
    plt.tight_layout()
    
    if output_path is None:
        output_path = Path("results/analysis/figures/accuracy_vs_budget.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Saved budget trade-off plot to {output_path}")
    return output_path


def generate_summary_json(
    summary_df: pd.DataFrame,
    gains_df: pd.DataFrame,
    ci_data: Dict[int, Tuple[float, float, float]],
    output_path: Optional[Path] = None,
) -> Path:
    """Generate a machine-readable JSON summary.
    
    Args:
        summary_df: Accuracy summary.
        gains_df: Marginal gains.
        ci_data: Confidence intervals.
        output_path: Where to save.
    
    Returns:
        Path to the saved JSON.
    """
    summary = {
        "accuracy_by_n": {},
        "marginal_gains": [],
        "confidence_intervals": {},
    }
    
    for _, row in summary_df.iterrows():
        n = int(row["N"])
        summary["accuracy_by_n"][str(n)] = {
            "N": n,
            "total": int(row["total"]),
            "correct": int(row["correct"]),
            "incorrect": int(row["incorrect"]),
            "accuracy": float(row["accuracy"]),
        }
    
    for _, row in gains_df.iterrows():
        summary["marginal_gains"].append({
            "from_N": int(row["from_N"]),
            "to_N": int(row["to_N"]),
            "delta_accuracy": float(row["delta_accuracy"]),
            "additional_generations": int(row["additional_generations"]),
            "accuracy_gain_per_generation": float(row["accuracy_gain_per_generation"]),
        })
    
    for n, (acc, lower, upper) in ci_data.items():
        summary["confidence_intervals"][str(n)] = {
            "accuracy": acc,
            "ci_lower": lower,
            "ci_upper": upper,
            "confidence_level": 0.95,
        }
    
    if output_path is None:
        output_path = Path("results/analysis/summary.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    
    print(f"Saved summary JSON to {output_path}")
    return output_path


def _resolve_vertical_positions(
    ys: List[float], min_gap: float, y_min: float, y_max: float
) -> List[float]:
    """Spread sorted y-values so adjacent text labels stay separated by min_gap."""
    if not ys:
        return []
    placed = list(ys)
    for i in range(1, len(placed)):
        if placed[i] - placed[i - 1] < min_gap:
            placed[i] = placed[i - 1] + min_gap

    # Center the adjusted group around its original midpoint, then clamp to bounds.
    shift = (sum(ys) / len(ys)) - (sum(placed) / len(placed))
    placed = [y + shift for y in placed]

    if placed[-1] > y_max:
        placed[-1] = y_max
        for i in range(len(placed) - 2, -1, -1):
            if placed[i + 1] - placed[i] < min_gap:
                placed[i] = placed[i + 1] - min_gap

    if placed[0] < y_min:
        placed[0] = y_min
        for i in range(1, len(placed)):
            if placed[i] - placed[i - 1] < min_gap:
                placed[i] = placed[i - 1] + min_gap

    return placed


def create_multi_model_comparison_plot(
    model_results: Dict[str, Tuple[pd.DataFrame, Dict[int, Tuple[float, float, float]]]],
    output_path: Optional[Path] = None,
) -> Path:
    """Plot accuracy vs. number of generations across multiple models.

    Args:
        model_results: Mapping from display label -> (summary_df, ci_data).
        output_path: Where to save the figure.

    Returns:
        Path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    markers = ["o", "s", "^", "D", "v", "P"]

    all_n = set()
    all_lowers = []
    all_uppers = []
    points_by_n: Dict[int, List[Tuple[float, str, float]]] = {}

    for idx, (label, (summary_df, ci_data)) in enumerate(model_results.items()):
        sorted_df = summary_df.sort_values("N")
        n_values = sorted_df["N"].values
        all_n.update(int(n) for n in n_values)
        accuracies = sorted_df["accuracy"].values * 100
        color = palette[idx % len(palette)]
        marker = markers[idx % len(markers)]

        for n_val, acc_val in zip(n_values, accuracies):
            points_by_n.setdefault(int(n_val), []).append((float(acc_val), color, idx))

        if ci_data:
            ci_lower = np.array([ci_data[int(n)][1] * 100 for n in n_values])
            ci_upper = np.array([ci_data[int(n)][2] * 100 for n in n_values])
            all_lowers.extend(ci_lower.tolist())
            all_uppers.extend(ci_upper.tolist())
            ax.plot(
                n_values, accuracies, marker=marker, linewidth=2.2, markersize=7,
                color=color, label=label, zorder=3,
            )
            ax.fill_between(n_values, ci_lower, ci_upper, color=color, alpha=0.12, zorder=1)
        else:
            all_lowers.extend(accuracies.tolist())
            all_uppers.extend(accuracies.tolist())
            ax.plot(
                n_values, accuracies, marker=marker, linewidth=2.2, markersize=7,
                color=color, label=label, zorder=3,
            )

    y_low = max(0.0, (min(all_lowers) - 4.0) if all_lowers else 40.0)
    y_high = (max(all_uppers) + 8.0) if all_uppers else 108.0
    min_gap = max(2.8, (y_high - y_low) * 0.048)

    for n_val, pts in points_by_n.items():
        pts_sorted = sorted(pts, key=lambda item: (item[0], item[2]))
        placed_ys = _resolve_vertical_positions(
            [p[0] for p in pts_sorted],
            min_gap=min_gap,
            y_min=y_low + 2.0,
            y_max=y_high - 1.5,
        )
        for (orig_y, color, _), label_y in zip(pts_sorted, placed_ys):
            needs_leader = abs(label_y - orig_y) > 0.6
            ax.annotate(
                f"{orig_y:.1f}%",
                xy=(n_val, orig_y),
                xytext=(n_val, label_y),
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color=color,
                bbox=dict(
                    boxstyle="round,pad=0.15",
                    facecolor="white",
                    edgecolor=color,
                    alpha=0.92,
                    linewidth=0.7,
                ),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.7) if needs_leader else None,
                zorder=5,
            )

    ax.set_xlabel("Number of Generations (N)", fontsize=13)
    ax.set_ylabel("Exact-Match Accuracy (%)", fontsize=13)
    ax.set_title(
        "Inference-Time Scaling Across Model Families\n(GSM8K Exact-Match Accuracy with 95% Bootstrap CI)",
        fontsize=14, fontweight="bold",
    )
    sorted_n = sorted(all_n)
    if sorted_n:
        ax.set_xticks(sorted_n)
        ax.set_xlim(min(sorted_n) - 1.0, max(sorted_n) + 1.5)
    ax.set_ylim(y_low, y_high)
    y_ticks = [t for t in range(0, 101, 10) if t >= y_low - 2]
    if y_ticks:
        ax.set_yticks(y_ticks)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path is None:
        output_path = Path("results/analysis/figures/multi_model_comparison.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved multi-model comparison plot to {output_path}")
    return output_path


def create_multi_model_marginal_gain_plot(
    model_gains: Dict[str, pd.DataFrame],
    output_path: Optional[Path] = None,
) -> Path:
    """Plot grouped marginal accuracy gains across models per budget transition."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    model_names = list(model_gains.keys())
    if not model_names:
        return output_path or Path("results/analysis/figures/multi_model_marginal_gain.png")

    transition_pairs = sorted(
        {
            (int(r["from_N"]), int(r["to_N"]))
            for df in model_gains.values()
            for _, r in df.iterrows()
        }
    )
    transitions = [f"{from_n}->{to_n}" for from_n, to_n in transition_pairs]
    x = np.arange(len(model_names))
    width = 0.8 / max(len(transition_pairs), 1)

    lookup = {
        name: {
            (int(r["from_N"]), int(r["to_N"])): float(r["delta_accuracy"]) * 100
            for _, r in df.iterrows()
        }
        for name, df in model_gains.items()
    }

    all_deltas = []
    for idx, (pair, label) in enumerate(zip(transition_pairs, transitions)):
        deltas = [lookup[name].get(pair, 0.0) for name in model_names]
        all_deltas.extend(deltas)
        offset = (idx - (len(transition_pairs) - 1) / 2) * width
        bars = ax.bar(
            x + offset, deltas, width=width,
            color=palette[idx % len(palette)], label=label, edgecolor="white", linewidth=0.5,
        )
        for bar, val in zip(bars, deltas):
            y_pos = bar.get_height()
            label_text = f"{val:+.1f}" if abs(val) >= 0.05 else "0.0"
            ax.annotate(
                label_text,
                xy=(bar.get_x() + bar.get_width() / 2.0, y_pos),
                xytext=(0, 3 if y_pos >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if y_pos >= 0 else "top",
                fontsize=8,
                fontweight="bold",
            )

    if all_deltas:
        min_d = min(all_deltas)
        max_d = max(all_deltas)
        span = max(max_d - min_d, 1.0)
        y_bottom = (min_d - 0.14 * span) if min_d < 0 else min(0.0, min_d)
        y_top = max_d + 0.14 * span
        ax.set_ylim(y_bottom, y_top)

    ax.set_xlabel("Model", fontsize=13)
    ax.set_ylabel("Accuracy Improvement (pp)", fontsize=13)
    ax.set_title("Marginal Accuracy Gain Across Models by Budget Transition", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.legend(title="Budget Transition (N)", fontsize=10, title_fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if output_path is None:
        output_path = Path("results/analysis/figures/multi_model_marginal_gain.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved multi-model marginal gain plot to {output_path}")
    return output_path
