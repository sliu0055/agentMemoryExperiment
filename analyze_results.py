"""
Analyse and visualise experiment results.

Usage
-----
    python analyze_results.py results/results_*.json
    python analyze_results.py results/results_20240101_120000.json

Outputs
-------
- Printed accuracy / latency / token tables to stdout
- results/accuracy_by_split.png   — bar chart of scores by strategy × split
- results/latency_tokens.png      — bar charts of latency and token usage
"""

import sys
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

import config


def load_records(paths: list[str]) -> list[dict]:
    records = []
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        records.extend(data)
    print(f"Loaded {len(records)} records from {len(paths)} file(s).")
    return records


def build_df(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────────────────────
# Tables
# ──────────────────────────────────────────────────────────────────────────────

def print_accuracy_table(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("ACCURACY  (LLM-as-Judge score, 0–1)  —  mean ± std")
    print("=" * 70)
    pivot = df.groupby(["strategy", "split"])["score"].agg(["mean", "std", "count"])
    pivot["mean±std"] = pivot.apply(
        lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}  (n={int(r['count'])})", axis=1
    )
    print(pivot[["mean±std"]].to_string())


def print_overall_accuracy(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("OVERALL ACCURACY  (averaged across all splits)")
    print("=" * 70)
    overall = df.groupby("strategy")["score"].agg(["mean", "std", "count"])
    for strat, row in overall.iterrows():
        print(f"  {strat:<14}  {row['mean']:.3f} ± {row['std']:.3f}  (n={int(row['count'])})")


def print_efficiency_table(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("EFFICIENCY  —  median latency (ms)  |  median tokens per question")
    print("=" * 70)
    eff = df.groupby("strategy").agg(
        latency_median=("latency_ms", "median"),
        latency_p95=("latency_ms", lambda x: np.percentile(x, 95)),
        tokens_median=("tokens", "median"),
    )
    print(eff.round(1).to_string())


# ──────────────────────────────────────────────────────────────────────────────
# Charts
# ──────────────────────────────────────────────────────────────────────────────

STRATEGY_COLORS = {
    "rag": "#4C72B0",
    "local_file": "#DD8452",
    "aws": "#55A868",
}


def plot_accuracy_by_split(df: pd.DataFrame, out_dir: str) -> None:
    splits = sorted(df["split"].unique())
    strategies = sorted(df["strategy"].unique())
    n_splits = len(splits)
    n_strats = len(strategies)
    bar_width = 0.8 / n_strats
    x = np.arange(n_splits)

    fig, ax = plt.subplots(figsize=(max(8, n_splits * 2), 5))

    for i, strat in enumerate(strategies):
        means, stds = [], []
        for split in splits:
            sub = df[(df["strategy"] == strat) & (df["split"] == split)]["score"]
            means.append(sub.mean() if len(sub) > 0 else 0)
            stds.append(sub.std() if len(sub) > 1 else 0)
        offset = (i - n_strats / 2 + 0.5) * bar_width
        color = STRATEGY_COLORS.get(strat, f"C{i}")
        ax.bar(
            x + offset,
            means,
            bar_width * 0.9,
            yerr=stds,
            label=strat,
            color=color,
            capsize=4,
            error_kw={"elinewidth": 1.5},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=12)
    ax.set_ylabel("LLM-as-Judge Score (0–1)", fontsize=12)
    ax.set_title("Memory Strategy Accuracy by Dataset Split", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Strategy", fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    path = os.path.join(out_dir, "accuracy_by_split.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {path}")


def plot_efficiency(df: pd.DataFrame, out_dir: str) -> None:
    strategies = sorted(df["strategy"].unique())
    colors = [STRATEGY_COLORS.get(s, f"C{i}") for i, s in enumerate(strategies)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Latency
    ax = axes[0]
    medians = [df[df["strategy"] == s]["latency_ms"].median() for s in strategies]
    p95s = [np.percentile(df[df["strategy"] == s]["latency_ms"], 95) for s in strategies]
    x = np.arange(len(strategies))
    ax.bar(x, medians, color=colors, alpha=0.85, label="median")
    ax.bar(x, p95s, color=colors, alpha=0.35, label="p95", width=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=11)
    ax.set_ylabel("Latency (ms)", fontsize=11)
    ax.set_title("Latency per Question (median & p95)", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    # Tokens
    ax = axes[1]
    token_medians = [df[df["strategy"] == s]["tokens"].median() for s in strategies]
    ax.bar(x, token_medians, color=colors, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=11)
    ax.set_ylabel("Tokens", fontsize=11)
    ax.set_title("Median Tokens per Question", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    path = os.path.join(out_dir, "latency_tokens.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_score_distribution(df: pd.DataFrame, out_dir: str) -> None:
    strategies = sorted(df["strategy"].unique())
    fig, axes = plt.subplots(1, len(strategies), figsize=(5 * len(strategies), 4), sharey=True)
    if len(strategies) == 1:
        axes = [axes]

    for ax, strat in zip(axes, strategies):
        scores = df[df["strategy"] == strat]["score"]
        color = STRATEGY_COLORS.get(strat, "steelblue")
        ax.hist(scores, bins=10, range=(0, 1), color=color, alpha=0.8, edgecolor="white")
        ax.set_title(strat, fontsize=12, fontweight="bold")
        ax.set_xlabel("Score", fontsize=10)
        ax.axvline(scores.mean(), color="red", linestyle="--", linewidth=1.5, label=f"mean={scores.mean():.2f}")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Count", fontsize=10)
    fig.suptitle("Score Distribution by Strategy", fontsize=13, fontweight="bold")

    path = os.path.join(out_dir, "score_distribution.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        # Try to find the latest results file automatically
        results_dir = Path(config.RESULTS_DIR)
        files = sorted(results_dir.glob("results_*.json"))
        if not files:
            print(
                "Usage: python analyze_results.py results/results_*.json\n"
                "No results files found in results/."
            )
            return
        paths = [str(files[-1])]
        print(f"Auto-selected latest results file: {paths[0]}")
    else:
        paths = sys.argv[1:]

    records = load_records(paths)
    if not records:
        print("No records found.")
        return

    df = build_df(records)
    out_dir = config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    print_accuracy_table(df)
    print_overall_accuracy(df)
    print_efficiency_table(df)

    plot_accuracy_by_split(df, out_dir)
    plot_efficiency(df, out_dir)
    plot_score_distribution(df, out_dir)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
