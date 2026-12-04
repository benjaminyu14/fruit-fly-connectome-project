"""Verify and summarize the direct 6×6 study from its raw episode records."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .direct_study import (
    DEFAULT_ROOT, ENV, GRAPHS, TEST_START, TRANSFER_ROOT, VALIDATION_START,
    cells, direct_dir, evaluation_targets, final_policy_hashes,
)
from .study import (
    BUDGET, CHECKPOINTS, HELD_OUT_EPISODES, INTERVAL, MAIN_AGENTS, SEEDS,
    SWAP_SEEDS, VALIDATION_EPISODES,
)
from .study_report import COLORS, LABELS, describe, read_episodes, read_json, save_table

MILESTONES = ("picked_up_key", "opened_door", "success")


def counts(rows):
    return {key: sum(row[key] for row in rows) for key in MILESTONES} | {"episodes": len(rows)}


def read_training_run(directory, width, agent, seed, expected_graph=None):
    config = read_json(directory / "config.json")
    expected = {
        "env": ENV, "agent": agent, "seed": seed, "steps": BUDGET,
        "eval_every": INTERVAL, "episodes": VALIDATION_EPISODES,
        "validation_first_seed": VALIDATION_START, "resolved_hidden_size": width,
        "device": "cpu", "novelty": 0.02, "key_bonus": 0.10, "door_bonus": 0.20,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Training config differs from protocol at {directory}")
    graph_data = {}
    if expected_graph is not None:
        actual_graph = read_json(directory / "graph.json")
        if actual_graph != read_json(expected_graph):
            raise ValueError(f"Training graph differs from scheduled graph at {directory}")
        if agent == "rewire":
            graph_data = actual_graph

    identity = {"width": width, "agent": agent, "seed": seed}
    series, validation = [], []
    with (directory / "validation.csv").open() as stream:
        for step, logged in zip(CHECKPOINTS, csv.DictReader(stream), strict=True):
            episodes = read_episodes(directory / f"validation-{step}.json",
                                     VALIDATION_START, VALIDATION_EPISODES)
            totals = counts(episodes)
            if int(logged["steps"]) != step or any(
                float(logged[key]) != totals[key] / totals["episodes"] for key in MILESTONES
            ):
                raise ValueError(f"Validation log and episode traces disagree at {directory}")
            series.append(totals["success"] / totals["episodes"])
            validation.append(identity | {"steps": step} | totals)

    return identity | {
        "mean_validation": mean(series), "final_validation": series[-1],
        "first_checkpoint_90pct": next((step for step, value in zip(CHECKPOINTS, series)
                                        if value >= 0.9), None),
        "parameters": config["parameters"], "rewire_seed": graph_data.get("rewire_seed"),
        "rewire_sha256": graph_data.get("rewire_sha256"),
        "shared_fly_edges": graph_data.get("shared_edges"),
    }, validation


def training_results(root, graphs=GRAPHS, agents=MAIN_AGENTS):
    per_run, validation = [], []
    for width, agent, seed in cells(graphs, agents):
        directory = direct_dir(root, width, agent, seed)
        expected_graph = graphs[width] if agent == "fly" else None
        if agent == "rewire":
            swap_seed = SWAP_SEEDS[SEEDS.index(seed)]
            expected_graph = root / str(width) / f"rewire-{swap_seed}.json"
        result, rows = read_training_run(directory, width, agent, seed, expected_graph)
        per_run.append(result)
        validation.extend(rows)
    return per_run, validation


def read_held_out(source, output, test_start):
    config = read_json(output / "config.json")
    if (config["env"] != ENV or config["sample"] or config["seed_start"] != test_start
            or config["episodes"] != HELD_OUT_EPISODES
            or Path(config["policy"]).parts[-2:] != (source.name, "policy.zip")):
        raise ValueError(f"Unexpected test settings at {output}")
    return read_episodes(output / "episodes.json", test_start, HELD_OUT_EPISODES)


def held_out_results(targets, test_start=TEST_START):
    counts_table, episode_table = [], []
    for key, source, output in targets:
        training, width, run = key.split("/")
        agent, seed = run.split("-")
        episodes = read_held_out(source, output, test_start)
        identity = {"training": training, "width": int(width), "agent": agent, "seed": int(seed)}
        counts_table.append(identity | counts(episodes))
        episode_table.extend(
            identity | {name if name != "seed" else "layout_seed": value
                        for name, value in episode.items() if name != "actions"}
            for episode in episodes
        )
    return counts_table, episode_table


def pair_differences(per_run):
    values = {(r["width"], r["agent"], r["seed"]): r["mean_validation"] for r in per_run}
    rows = []
    for seed in SEEDS:
        for width in GRAPHS:
            for control in ("rewire", "gru"):
                delta = values[width, "fly", seed] - values[width, control, seed]
                rows.append({"contrast": f"fly minus {control}, {width} units", "seed": seed,
                             "difference": delta})
        for agent in MAIN_AGENTS:
            delta = values[256, agent, seed] - values[128, agent, seed]
            rows.append({"contrast": f"256 minus 128, {agent}", "seed": seed, "difference": delta})
        rows.append({"contrast": "change in fly versus rewire gap at 256", "seed": seed,
                     "difference": (values[256, "fly", seed] - values[256, "rewire", seed])
                                   - (values[128, "fly", seed] - values[128, "rewire", seed])})
    return rows


def plot(output, validation, held_out):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for ax, width in zip((left, right), GRAPHS):
        for agent in MAIN_AGENTS:
            values = [[row["success"] / row["episodes"] for row in validation
                       if row["width"] == width and row["agent"] == agent and row["steps"] == step]
                      for step in CHECKPOINTS]
            x = [step / 1000 for step in CHECKPOINTS]
            for curve in zip(*values):
                ax.plot(x, curve, color=COLORS[agent], alpha=0.15, linewidth=1)
            ax.plot(x, [mean(group) for group in values], "o-", color=COLORS[agent],
                    linewidth=2, markersize=4, label=LABELS[agent])
        ax.set(title=f"{width} recurrent units", xlabel="Training steps (thousands)",
               ylabel="6×6 validation success", ylim=(-0.03, 1.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e7ec")
    left.legend(loc="upper left", frameon=False)
    fig.suptitle("Learning DoorKey with direct 6×6 training", fontsize=16, fontweight="bold")
    fig.savefig(output / "learning-curves.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5), layout="constrained")
    groups = [("transfer", 128, "5×5 training, 128 units", "#a5b0be"),
              ("direct", 128, "6×6 training, 128 units", "#17658a"),
              ("direct", 256, "6×6 training, 256 units", "#a84417")]
    for j, (training, width, label, color) in enumerate(groups):
        for i, agent in enumerate(MAIN_AGENTS):
            values = [row["success"] / row["episodes"] for row in held_out
                      if (row["training"], row["width"], row["agent"]) == (training, width, agent)]
            x = i + (j - 1) * 0.25
            ax.bar(x, mean(values), width=0.21, color=color, alpha=0.75,
                   label=label if i == 0 else None)
            ax.scatter([x + (k - 2) * 0.025 for k in range(len(values))], values,
                       color="#233449", s=16, zorder=3)
    ax.set_xticks(range(len(MAIN_AGENTS)), [LABELS[agent] for agent in MAIN_AGENTS])
    ax.set(ylabel="Success on fresh 6×6 seeds", ylim=(-0.02, 1.09))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e7ec")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=3, frameon=False)
    fig.savefig(output / "held-out-6x6.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    targets = list(evaluation_targets(root))
    frozen = read_json(root / "held-out-policies.json")
    if frozen != final_policy_hashes(targets):
        raise ValueError("Policy hashes differ from the frozen set")
    prior = read_json(TRANSFER_ROOT / "held-out-policies.json")
    if any(frozen[f"transfer/128/{key}"] != digest for key, digest in prior.items()):
        raise ValueError("Transfer policies differ from the earlier 5×5 study")

    runs, validation = training_results(root)
    held_out, episodes = held_out_results(targets)
    paired = pair_differences(runs)
    summary = {
        "mean_validation": {
            f"{width}/{agent}": describe([r["mean_validation"] for r in runs
                                         if (r["width"], r["agent"]) == (width, agent)])
            for width in GRAPHS for agent in MAIN_AGENTS
        },
        "held_out": {
            f"{training}/{width}/{agent}": {
                key: describe([r[key] / r["episodes"] for r in held_out
                               if (r["training"], r["width"], r["agent"]) == (training, width, agent)])
                for key in MILESTONES
            }
            for training, width in (("direct", 128), ("direct", 256), ("transfer", 128))
            for agent in MAIN_AGENTS
        },
        "paired_validation_differences": {
            contrast: describe([r["difference"] for r in paired if r["contrast"] == contrast])
            for contrast in dict.fromkeys(r["contrast"] for r in paired)
        },
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("per-run", runs), ("validation", validation), ("held-out", held_out),
                       ("held-out-episodes", episodes), ("paired", paired)):
        save_table(args.output / f"{name}.csv", rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "held-out-policies.json").write_text(json.dumps(frozen, indent=2) + "\n")
    plot(args.output, validation, held_out)


if __name__ == "__main__":
    main()
