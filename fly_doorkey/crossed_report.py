"""Audit and summarize the crossed-rewire study from its raw run and evaluation records."""

import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .crossed_study import (
    DEFAULT_ROOT, FAMILIES, SWAPS, TEST_START, cells, evaluation_targets, graph_hashes,
    graph_path, is_archived, key, source_dir, verify_archived,
)
from .direct_report import counts, read_held_out, read_training_run
from .direct_study import final_policy_hashes
from .study import CHECKPOINTS, SEEDS, VALIDATION_EPISODES
from .study_report import describe, read_json, save_table
from .subgraph_study import WIDTH

FAMILY_LABELS = {"cx": "Central complex", "mb": "Mushroom body"}


def audit_frozen(root, targets):
    manifests = {
        "graphs": graph_hashes(),
        "archived-policies": verify_archived(root),
        "held-out-policies": final_policy_hashes(targets),
    }
    for name, expected in manifests.items():
        if read_json(root / f"{name}.json") != expected:
            raise ValueError(f"Frozen {name} differ from the current experiment inputs")
    return manifests


def read_results(root, targets):
    per_run, validation, held_out, held_out_episodes = [], [], [], []
    by_key = {code: (source, output) for code, source, output in targets}
    ppo_settings = None
    ppo_fields = ("n_envs", "n_steps", "batch_size", "n_epochs", "learning_rate", "gamma",
                  "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm", "num_timesteps")
    for family, swap, seed in cells():
        source = source_dir(root, family, swap, seed)
        agent = "fly" if swap is None else "rewire"
        run, schedule = read_training_run(source, WIDTH, agent, seed, graph_path(family, swap))
        with ZipFile(source / "policy.zip") as policy:
            settings = json.loads(policy.read("data"))
        current_ppo = {field: settings[field] for field in ppo_fields}
        if ppo_settings is None:
            ppo_settings = current_ppo
        if current_ppo != ppo_settings:
            raise ValueError(f"PPO settings differ at {source}")
        identity = {
            "family": family, "agent": agent, "training_seed": seed, "swap_seed": swap,
            "archived": is_archived(swap, seed),
        }
        per_run.append(identity | {k: v for k, v in run.items() if k not in ("agent", "seed")})
        validation.extend(identity | {k: v for k, v in row.items() if k not in ("agent", "seed")}
                          for row in schedule)

        _, output = by_key[key(family, swap, seed)]
        if Path(read_json(output / "config.json")["policy"]).resolve() != source / "policy.zip":
            raise ValueError(f"Evaluation used the wrong source checkpoint at {output}")
        holdout = read_held_out(source, output, TEST_START)
        held_out.append(identity | counts(holdout))
        held_out_episodes.extend(
            identity | {k if k != "seed" else "layout_seed": v for k, v in row.items() if k != "actions"}
            for row in holdout
        )
    for family in FAMILIES:
        if len({r["parameters"] for r in per_run if r["family"] == family}) != 1:
            raise ValueError(f"Parameter counts differ within {family}")
    return per_run, validation, held_out, held_out_episodes, ppo_settings


def validation_comparisons(per_run):
    episodes = len(CHECKPOINTS) * VALIDATION_EPISODES
    totals = {(r["family"], r["swap_seed"], r["training_seed"]):
              round(r["mean_validation"] * episodes) for r in per_run}
    scores = {key: total / episodes for key, total in totals.items()}
    paired, graph_summary = [], []
    for family in FAMILIES:
        for seed in SEEDS:
            rewire_total = sum(totals[family, swap, seed] for swap in SWAPS)
            fly_total = totals[family, None, seed]
            paired.append({
                "family": family, "training_seed": seed, "fly_score": fly_total / episodes,
                "rewire_mean": rewire_total / (episodes * len(SWAPS)),
                "fly_minus_rewire_mean": (len(SWAPS) * fly_total - rewire_total)
                                         / (episodes * len(SWAPS)),
            })
        for swap in (None, *SWAPS):
            values = [scores[family, swap, seed] for seed in SEEDS]
            graph_summary.append({"family": family, "swap_seed": swap, **describe(values)})
    return scores, paired, graph_summary


def plot(output, scores, paired):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    limit = max(scores.values())
    for ax, (family, label) in zip(axes, FAMILY_LABELS.items(), strict=True):
        matrix = [[scores[family, swap, seed] for swap in (None, *SWAPS)] for seed in SEEDS]
        heatmap = ax.imshow(matrix, vmin=0, vmax=limit, cmap="Blues", aspect="auto")
        ax.set_xticks(range(4), ["Fly mask", *(f"Rewire {swap}" for swap in SWAPS)])
        ax.set_yticks(range(len(SEEDS)), SEEDS)
        ax.set(title=label, ylabel="Training seed")
        for i, row in enumerate(matrix):
            for j, score in enumerate(row):
                ax.text(j, i, f"{score:.1%}", ha="center", va="center",
                        color="white" if score > limit * 0.62 else "#12243a")
    bar = fig.colorbar(heatmap, ax=axes, shrink=0.93)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Mean validation success across nine training checkpoints",
                 fontsize=16, fontweight="bold")
    fig.savefig(output / "crossed-validation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.2), layout="constrained")
    for family, color, offset in (("cx", "#155b8a", -0.10), ("mb", "#64418d", 0.10)):
        gaps = [100 * row["fly_minus_rewire_mean"] for row in paired if row["family"] == family]
        ax.scatter([i + offset for i in range(len(SEEDS))], gaps, label=FAMILY_LABELS[family],
                   color=color, s=40)
    ax.axhline(0, color="#3a4754", linewidth=1)
    ax.set_xticks(range(len(SEEDS)), SEEDS)
    ax.set(xlabel="Matched training seed", ylabel="Validation gap (percentage points)",
           title="Fly-mask score minus the mean of its three rewires")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e7ec")
    ax.legend(frameon=False)
    fig.savefig(output / "paired-gaps.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    targets = list(evaluation_targets(root))
    frozen = audit_frozen(root, targets)
    runs, validation, held_out, episodes, ppo = read_results(root, targets)
    scores, paired, by_graph = validation_comparisons(runs)

    summary = {}
    for family in FAMILIES:
        gaps = [r["fly_minus_rewire_mean"] for r in paired if r["family"] == family]
        graph_means = [r["mean"] for r in by_graph
                       if r["family"] == family and r["swap_seed"] is not None]
        seed_means = [r["rewire_mean"] for r in paired if r["family"] == family]
        totals = {}
        for agent in ("fly", "rewire"):
            group = [r for r in held_out if r["family"] == family and r["agent"] == agent]
            totals[agent] = {k: sum(r[k] for r in group)
                             for k in ("success", "episodes", "picked_up_key", "opened_door")}
        summary[family] = {
            "mean_fly_validation": mean(scores[family, None, seed] for seed in SEEDS),
            "mean_rewire_validation": mean(seed_means),
            "paired_gap": describe(gaps),
            "fly_wins_by_training_seed": sum(gap > 0 for gap in gaps),
            "ties_by_training_seed": sum(gap == 0 for gap in gaps),
            "rewire_graph_mean_range": [min(graph_means), max(graph_means)],
            "rewire_training_seed_mean_range": [min(seed_means), max(seed_means)],
            "held_out": totals,
        }

    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("per-run", runs), ("validation", validation), ("paired", paired),
                       ("by-graph", by_graph), ("held-out", held_out), ("held-out-episodes", episodes)):
        save_table(args.output / f"{name}.csv", rows)
    for name, data in (("summary", summary), ("ppo-settings", ppo), *frozen.items()):
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    plot(args.output, scores, paired)


if __name__ == "__main__":
    main()
