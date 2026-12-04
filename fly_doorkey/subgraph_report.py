"""Verify and summarize the second-subgraph study."""

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .direct_report import held_out_results, training_results
from .study import CHECKPOINTS, SEEDS
from .study_report import describe, read_json, save_table
from .subgraph_study import (
    CX_GRAPHS, DEFAULT_ROOT, MASK_AGENTS, MB_GRAPHS, REFERENCE_ROOT, TEST_START,
    frozen_policies, targets,
)

CONDITIONS = {
    ("mb", "fly"): ("Mushroom-body mask", "#64418d", "-", "o"),
    ("mb", "rewire"): ("Mushroom-body rewire", "#64418d", "--", "s"),
    ("reference", "fly"): ("Central-complex mask", "#155b8a", "-", "o"),
    ("reference", "rewire"): ("Central-complex rewire", "#155b8a", "--", "s"),
    ("reference", "gru"): ("GRU", "#367350", "-.", "^"),
}


def paired_differences(runs):
    scores = {(row["training"], row["agent"], row["seed"]): row["mean_validation"]
              for row in runs}
    rows = []
    for seed in SEEDS:
        mb_gap = scores["mb", "fly", seed] - scores["mb", "rewire", seed]
        cx_gap = scores["reference", "fly", seed] - scores["reference", "rewire", seed]
        rows.append({"seed": seed, "mb_minus_own_rewire": mb_gap, "cx_minus_own_rewire": cx_gap,
                     "difference_between_gaps": mb_gap - cx_gap})
    return rows


def plot(path, validation, paired):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (curves, gaps) = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained",
                                      width_ratios=(1.55, 1))
    for condition, (label, color, line, marker) in CONDITIONS.items():
        means = [
            mean(row["success"] / row["episodes"] for row in validation
                 if (row["training"], row["agent"], row["steps"]) == (*condition, step))
            for step in CHECKPOINTS
        ]
        curves.plot([step / 1000 for step in CHECKPOINTS], means, label=label, color=color,
                    linestyle=line, marker=marker, markersize=4, linewidth=2)
    curves.set(title="Mean learning curves across five training seeds",
               xlabel="Training steps (thousands)", ylabel="6×6 validation success",
               ylim=(-0.03, 1.05))
    curves.yaxis.set_major_formatter(PercentFormatter(1))
    curves.legend(loc="upper left", frameon=False, fontsize=9)
    for key, label, color, offset in (
        ("mb_minus_own_rewire", "Mushroom body", "#64418d", -0.10),
        ("cx_minus_own_rewire", "Central complex", "#155b8a", 0.10),
    ):
        gaps.scatter([i + offset for i in range(len(SEEDS))], [100 * row[key] for row in paired],
                     label=label, color=color, s=36)
    gaps.axhline(0, color="#434b55", linewidth=1)
    gaps.set(title="Fly mask score minus its rewire",
             xlabel="Paired training seed", ylabel="Validation gap (percentage points)")
    gaps.set_xticks(range(len(SEEDS)), SEEDS)
    gaps.legend(loc="best", frameon=False, fontsize=9)
    for ax in (curves, gaps):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e7ec")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    evaluation_targets = list(targets(root))
    frozen = read_json(root / "held-out-policies.json")
    if frozen != frozen_policies(evaluation_targets):
        raise ValueError("Held-out evaluation checkpoint hashes differ from the frozen set")

    mb_runs, mb_validation = training_results(root, MB_GRAPHS, MASK_AGENTS)
    cx_runs, cx_validation = training_results(REFERENCE_ROOT, CX_GRAPHS)
    runs = [{"training": "mb"} | row for row in mb_runs] + [
        {"training": "reference"} | row for row in cx_runs
    ]
    validation = [{"training": "mb"} | row for row in mb_validation] + [
        {"training": "reference"} | row for row in cx_validation
    ]
    held_out, episodes = held_out_results(evaluation_targets, TEST_START)
    paired = paired_differences(runs)
    summary = {
        "mean_validation": {
            label: describe([row["mean_validation"] for row in runs
                             if (row["training"], row["agent"]) == condition])
            for condition, (label, *_) in CONDITIONS.items()
        },
        "held_out_success": {
            label: describe([row["success"] / row["episodes"] for row in held_out
                             if (row["training"], row["agent"]) == condition])
            for condition, (label, *_) in CONDITIONS.items()
        },
        "paired_validation_gaps": {
            key: describe([row[key] for row in paired]) for key in paired[0] if key != "seed"
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("per-run", runs), ("validation", validation), ("held-out", held_out),
                       ("held-out-episodes", episodes), ("paired", paired)):
        save_table(args.output / f"{name}.csv", rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "held-out-policies.json").write_text(json.dumps(frozen, indent=2) + "\n")
    plot(args.output / "learning-comparison.png", validation, paired)


if __name__ == "__main__":
    main()
