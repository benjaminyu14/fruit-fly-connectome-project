"""Verify the replication outputs and regenerate the tables and figure."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .env import DEFAULT_ENV, MILESTONES
from .experiment import VALIDATION_START
from .study import (
    BUDGET, CHECKPOINTS, CONDITIONS, GRAPH, HELD_OUT, HELD_OUT_EPISODES, INTERVAL,
    MAIN_AGENTS, SEEDS, SWAP_SEEDS, VALIDATION_EPISODES, policy_hashes, run_dir, training_complete,
)

LABELS = {
    "fly": "MaleCNS mask",
    "rewire": "Directed rewire",
    "gru": "GRU",
    "gru-novelty": "GRU, novelty only",
}
COLORS = {"fly": "#155b8a", "rewire": "#a84417", "gru": "#367350", "gru-novelty": "#67498e"}


def read_json(path):
    return json.loads(path.read_text())


def read_episodes(path, first_seed, count):
    rows = read_json(path)
    if [row["seed"] for row in rows] != list(range(first_seed, first_seed + count)):
        raise ValueError(f"Unexpected seed schedule in {path}")
    for row in rows:
        if row["success"] != (row["task_return"] > 0) or row["length"] != len(row["actions"]):
            raise ValueError(f"Episode outcome or action trace disagrees with metrics in {path}")
    return rows


def read_results(root):
    validation = []
    per_run = []
    held_out = []
    held_out_episodes = []
    fly_graph = read_json(GRAPH)
    fly_edges = fly_graph["fly_edges"]
    rewire_hashes = set()
    for condition in CONDITIONS:
        for seed, swap_seed in zip(SEEDS, SWAP_SEEDS, strict=True):
            directory = run_dir(root, condition, seed)
            if not training_complete(directory):
                raise ValueError(f"Incomplete training run: {directory}")
            config = read_json(directory / "config.json")
            bonus_ablation = condition == "gru-novelty"
            expected = {
                "agent": "gru" if bonus_ablation else condition,
                "novelty": 0.02, "key_bonus": 0.0 if bonus_ablation else 0.1,
                "door_bonus": 0.0 if bonus_ablation else 0.2,
                "seed": seed, "env": DEFAULT_ENV, "steps": BUDGET,
                "eval_every": INTERVAL, "device": "cpu",
                "episodes": VALIDATION_EPISODES, "resolved_hidden_size": 128,
                "validation_first_seed": VALIDATION_START,
            }
            if any(config[key] != value for key, value in expected.items()):
                raise ValueError(f"Unexpected training configuration: {directory}")
            run = {"condition": condition, "training_seed": seed}
            counts = []
            with (directory / "validation.csv").open() as stream:
                logged_metrics = list(csv.DictReader(stream))
            for step, logged in zip(CHECKPOINTS, logged_metrics, strict=True):
                rows = read_episodes(directory / f"validation-{step}.json",
                                     VALIDATION_START, VALIDATION_EPISODES)
                milestones = {key: sum(row[key] for row in rows) for key in MILESTONES}
                if any(float(logged[key]) != count / VALIDATION_EPISODES
                       for key, count in milestones.items()):
                    raise ValueError(f"Validation counts disagree with logs: {directory} at {step}")
                counts.append(milestones["success"])
                validation.append(run | {"steps": step, **milestones, "episodes": len(rows)})
            threshold = next((step for step, count in zip(CHECKPOINTS, counts, strict=True)
                              if count * 10 >= 9 * VALIDATION_EPISODES), None)
            control = {}
            if condition in ("fly", "rewire"):
                graph = read_json(directory / "graph.json")
                if any(graph[key] != fly_graph[key] for key in ("neuron_ids", "fly_edges")):
                    raise ValueError(f"MaleCNS topology changed: {directory}")
            if condition == "rewire":
                edges = graph["rewired_edges"]
                digest = hashlib.sha256(json.dumps(edges, separators=(",", ":")).encode()).hexdigest()
                if (graph["rewire_seed"] != swap_seed or graph["rewire_sha256"] != digest
                        or digest in rewire_hashes or len(set(map(tuple, edges))) != len(fly_edges)
                        or any(u == v for u, v in edges)
                        or any(Counter(edge[i] for edge in edges)
                               != Counter(edge[i] for edge in fly_edges) for i in (0, 1))):
                    raise ValueError(f"Invalid or repeated rewire: {directory}")
                rewire_hashes.add(digest)
                control = {
                    "rewire_seed": swap_seed,
                    "rewire_sha256": graph["rewire_sha256"],
                    "shared_fly_edges": graph["shared_edges"],
                }
            per_run.append(run | {
                "mean_validation_success": mean(counts) / VALIDATION_EPISODES,
                "first_checkpoint_at_90pct": threshold,
                "final_successes": counts[-1],
                "parameters": config["parameters"],
                "rewire_seed": control.get("rewire_seed"),
                "rewire_sha256": control.get("rewire_sha256"),
                "shared_fly_edges": control.get("shared_fly_edges"),
            })
            if bonus_ablation:
                continue
            for grid, first_seed in HELD_OUT:
                evaluation = directory / f"held-out-{grid}"
                eval_config = read_json(evaluation / "config.json")
                if (eval_config["sample"] or eval_config["seed_start"] != first_seed
                        or eval_config["env"] != f"MiniGrid-DoorKey-{grid}-v0"
                        or Path(eval_config["policy"]).parts[-2:] != (directory.name, "policy.zip")):
                    raise ValueError(f"Unexpected held-out configuration: {evaluation}")
                rows = read_episodes(evaluation / "episodes.json", first_seed, HELD_OUT_EPISODES)
                group = run | {"grid": grid}
                held_out.append(group | {key: sum(row[key] for row in rows) for key in MILESTONES}
                                | {"episodes": len(rows)})
                held_out_episodes.extend(
                    group | {key: value for key, value in row.items() if key != "actions"}
                    for row in rows
                )
    return validation, per_run, held_out, held_out_episodes


def save_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired_scores(per_run):
    scores = {(row["condition"], row["training_seed"]): row["mean_validation_success"]
              for row in per_run}
    return [
        {"training_seed": seed,
         "fly_minus_rewire": scores["fly", seed] - scores["rewire", seed],
         "fly_minus_gru": scores["fly", seed] - scores["gru", seed],
         "gru_all_minus_novelty": scores["gru", seed] - scores["gru-novelty", seed]}
        for seed in SEEDS
    ]


def describe(values):
    return {"mean": mean(values), "sample_sd": stdev(values)}


def plot_results(path, validation, paired, held_out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    curves, differences, ablation, transfer = axes.flat
    fig.suptitle("DoorKey replication  |  Five training seeds", fontsize=17, fontweight="bold")

    for ax, agents in ((curves, MAIN_AGENTS), (ablation, ("gru", "gru-novelty"))):
        for agent in agents:
            points = [[row["success"] / row["episodes"] for row in validation
                       if row["condition"] == agent and row["steps"] == step]
                      for step in CHECKPOINTS]
            x = [step / 1000 for step in CHECKPOINTS]
            for seed_curve in zip(*points, strict=True):
                ax.plot(x, seed_curve, color=COLORS[agent], alpha=0.15, linewidth=1)
            label = "GRU, all bonuses" if ax is ablation and agent == "gru" else LABELS[agent]
            ax.plot(x, [mean(group) for group in points], "o-", markersize=4,
                    color=COLORS[agent], label=label, linewidth=2)
        ax.set(xlabel="Training steps (thousands)", ylabel="Greedy validation success",
               ylim=(-0.03, 1.08))
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="upper left", frameon=False)
    curves.set_title("Matched training rewards", loc="left", fontweight="bold")
    ablation.set_title("Reward ablation on the GRU", loc="left", fontweight="bold")

    for column, color, name in (
        ("fly_minus_rewire", COLORS["rewire"], "Fly minus rewire"),
        ("fly_minus_gru", COLORS["gru"], "Fly minus GRU"),
    ):
        offset = -0.09 if column == "fly_minus_rewire" else 0.09
        differences.scatter([i + offset for i in range(len(SEEDS))],
                            [100 * row[column] for row in paired], label=name, color=color)
    differences.axhline(0, linewidth=1, color="#434b55")
    differences.set_xticks(range(len(SEEDS)), SEEDS)
    differences.set(xlabel="Paired training seed", ylabel="Mean validation gap (percentage points)")
    differences.set_title("Fly-mask differences by seed", loc="left", fontweight="bold")
    differences.legend(frameon=False)

    for i, agent in enumerate(MAIN_AGENTS):
        for j, (grid, _) in enumerate(HELD_OUT):
            values = [row["success"] / row["episodes"] for row in held_out
                      if row["condition"] == agent and row["grid"] == grid]
            x = i + (j - 0.5) * 0.28
            color = COLORS[agent] if j == 0 else "#aeb9c5"
            transfer.bar(x, mean(values), width=0.23, color=color, alpha=0.60)
            transfer.scatter([x + (k - 2) * 0.031 for k in range(len(values))], values,
                             color="#344257", s=13, zorder=3)
    transfer.set_xticks(range(3), ("Fly", "Rewire", "GRU"))
    transfer.set(ylabel="Greedy held-out success", ylim=(-0.03, 1.08))
    transfer.set_yticks([0, 0.25, 0.5, 0.75, 1])
    transfer.yaxis.set_major_formatter(PercentFormatter(1))
    transfer.set_title("Final policies on 5×5 (left) and 6×6 (right)", loc="left", fontweight="bold")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e7ec")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    frozen = read_json(root / "held-out-policies.json")
    if frozen != policy_hashes(root):
        raise ValueError("Held-out evaluation checkpoint hashes do not match the final policies")
    validation, runs, held_out, episodes = read_results(root)
    paired = paired_scores(runs)
    summary = {
        "mean_validation_success": {
            condition: describe([row["mean_validation_success"] for row in runs
                                 if row["condition"] == condition])
            for condition in CONDITIONS
        },
        "paired_validation_gaps": {
            key: describe([row[key] for row in paired]) for key in paired[0] if key != "training_seed"
        },
        "held_out_success": {
            condition: {
                grid: describe([row["success"] / row["episodes"] for row in held_out
                                if row["condition"] == condition and row["grid"] == grid])
                for grid, _ in HELD_OUT
            }
            for condition in MAIN_AGENTS
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("validation", validation), ("per-run", runs), ("paired", paired),
        ("held-out", held_out), ("held-out-episodes", episodes),
    ):
        save_table(args.output / f"{name}.csv", rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "held-out-policies.json").write_text(json.dumps(frozen, indent=2) + "\n")
    plot_results(args.output / "results.png", validation, paired, held_out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
