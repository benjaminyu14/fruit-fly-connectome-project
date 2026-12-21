"""Audit and summarize the DoorKey grid-size sweep."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .crossed_study import graph_hashes
from .direct_report import counts
from .direct_study import ENV
from .grid_scaling import (
    CHECKPOINTS, INTERVAL, MAX_STEPS, ROOT, SIZES, TEST_GAMES, TEST_START, TRAIN_SEEDS,
    VALIDATION_GAMES, VALIDATION_START, cells, final_hashes, scheduled_graph, source_dir,
)
from .study import BUDGET, MAIN_AGENTS
from .study_report import COLORS, LABELS, read_episodes, read_json, save_table

EVENTS = ("picked_up_key", "opened_door", "success")
CURVE_STYLES = {"fly": ("o", "-"), "rewire": ("s", "--"), "gru": ("^", "-.")}


def audit(root):
    if read_json(root / "graphs.json") != graph_hashes(("cx",)):
        raise ValueError("Frozen graph hashes differ")
    if read_json(root / "held-out-policies.json") != final_hashes(root):
        raise ValueError("Frozen policy hashes differ")
    with (root / "oracle.csv").open() as stream:
        oracle = {(int(r["size"]), r["split"], int(r["layout_seed"])): int(r["solution_steps"])
                  for r in csv.DictReader(stream)}
    expected = {(size, "test", seed) for size in SIZES
                for seed in range(TEST_START, TEST_START + TEST_GAMES)}
    expected |= {(size, "validation", seed) for size in SIZES[1:]
                 for seed in range(VALIDATION_START, VALIDATION_START + VALIDATION_GAMES)}
    if set(oracle) != expected or not all(0 < length <= MAX_STEPS for length in oracle.values()):
        raise ValueError("Incomplete or invalid layout certificates")
    return oracle


def read_results(root):
    run_rows, validation, evaluation, episodes = [], [], [], []
    common_ppo = None
    fields = ("n_envs", "n_steps", "batch_size", "n_epochs", "learning_rate", "gamma",
              "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm", "num_timesteps")
    for size, agent, seed in cells():
        identity = {"size": size, "agent": agent, "training_seed": seed}
        source = source_dir(root, size, agent, seed)
        config = read_json(source / "config.json")
        settings = {"env": ENV, "agent": agent, "seed": seed, "steps": BUDGET,
                    "device": "cpu", "resolved_hidden_size": 256, "novelty": .02,
                    "key_bonus": .10, "door_bonus": .20}
        if size != 6:
            settings |= {"grid_size": size, "max_steps": MAX_STEPS, "eval_every": INTERVAL,
                         "validation_first_seed": VALIDATION_START, "episodes": VALIDATION_GAMES}
        if any(config.get(key) != value for key, value in settings.items()):
            raise ValueError(f"Training settings differ at {source}")
        graph = scheduled_graph(agent, seed)
        if graph is not None and read_json(source / "graph.json") != read_json(graph):
            raise ValueError(f"Training graph differs at {source}")
        with ZipFile(source / "policy.zip") as archive:
            saved = json.loads(archive.read("data"))
        ppo = {field: saved[field] for field in fields}
        if common_ppo is not None and ppo != common_ppo:
            raise ValueError(f"PPO settings differ at {source}")
        common_ppo = ppo

        scores = []
        if size != 6:
            with (source / "validation.csv").open() as stream:
                for step, log in zip(CHECKPOINTS, csv.DictReader(stream), strict=True):
                    traces = read_episodes(source / f"validation-{step}.json",
                                          VALIDATION_START, VALIDATION_GAMES)
                    totals = counts(traces)
                    if int(log["steps"]) != step or any(
                        float(log[k]) != totals[k] / totals["episodes"] for k in EVENTS
                    ):
                        raise ValueError(f"Validation counts disagree at {source}")
                    validation.append(identity | {"steps": step} | totals)
                    scores.append(totals["success"] / totals["episodes"])

        output = root / "held-out" / f"{size}x{size}" / f"{agent}-{seed}"
        test = read_json(output / "config.json")
        expected = {"env": ENV, "grid_size": size, "max_steps": MAX_STEPS,
                    "episodes": TEST_GAMES, "sample": False, "seed_start": TEST_START,
                    "policy": str(source / "policy.zip")}
        if any(test.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Evaluation settings differ at {output}")
        traces = read_episodes(output / "episodes.json", TEST_START, TEST_GAMES)
        if any(row["length"] > MAX_STEPS for row in traces):
            raise ValueError(f"Episode exceeded the cap at {output}")
        totals = counts(traces)
        evaluation.append(identity | totals)
        run_rows.append(identity | {"parameters": config["parameters"],
                                    "mean_validation_success": mean(scores) if scores else None}
                        | {"held_out_success": totals["success"], "held_out_games": totals["episodes"]})
        episodes.extend(identity | {("layout_seed" if k == "seed" else k): v
                                    for k, v in row.items() if k != "actions"} for row in traces)
    return run_rows, validation, evaluation, episodes, common_ppo


def aggregate(rows):
    table = []
    for size in SIZES:
        for agent in MAIN_AGENTS:
            group = [r for r in rows if (r["size"], r["agent"]) == (size, agent)]
            if {r["training_seed"] for r in group} != set(TRAIN_SEEDS):
                raise ValueError("A condition is missing one or more training seeds")
            totals = {k: sum(r[k] for r in group) for k in (*EVENTS, "episodes")}
            table.append({"size": size, "agent": agent} | totals
                         | {"below_10pct": totals["success"] * 10 < totals["episodes"]})
    return table


def plot(output, rows, validation):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    for ax, event, title in zip(axes, EVENTS, ("Picked up the key", "Opened the door", "Reached the goal"), strict=True):
        for agent in MAIN_AGENTS:
            points = [r[event] / r["episodes"] for r in rows if r["agent"] == agent]
            marker, line = CURVE_STYLES[agent]
            ax.plot(range(len(SIZES)), points, label=LABELS[agent], marker=marker, linestyle=line,
                    color=COLORS[agent], linewidth=2, markersize=5)
        ax.set(title=title, xlabel="Training and test grid size", ylim=(-.04, 1.04))
        ax.set_xticks(range(len(SIZES)), [f"{s}×{s}" for s in SIZES])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#e0e6ec")
    axes[0].set_ylabel("Held-out episode rate")
    axes[-1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(output / "held-out-milestones.png", dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, size in zip(axes, SIZES[1:], strict=True):
        for agent in MAIN_AGENTS:
            points = [mean(r["success"] / r["episodes"] for r in validation
                           if (r["size"], r["agent"], r["steps"]) == (size, agent, step))
                      for step in CHECKPOINTS]
            marker, line = CURVE_STYLES[agent]
            ax.plot([step / 1000 for step in CHECKPOINTS], points, label=LABELS[agent],
                    marker=marker, linestyle=line,
                    color=COLORS[agent], linewidth=2, markersize=5)
        ax.set(title=f"{size}×{size} DoorKey", xlabel="Training steps (thousands)", ylim=(-.04, 1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#e0e6ec")
    axes[0].set_ylabel("Validation success")
    axes[-1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.savefig(output / "learning-curves.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    oracle = audit(root)
    runs, validation, final, episodes, ppo = read_results(root)
    summary = aggregate(final)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("per-run", runs), ("validation", validation), ("held-out", final),
                       ("held-out-episodes", episodes), ("summary", summary)):
        save_table(args.output / f"{name}.csv", rows)
    (args.output / "ppo-settings.json").write_text(json.dumps(ppo, indent=2) + "\n")
    for filename in ("oracle.csv", "held-out-policies.json", "graphs.json"):
        (args.output / filename).write_bytes((root / filename).read_bytes())
    plot(args.output, summary, validation)
    print("Verified layout certificates:", len(oracle))


if __name__ == "__main__":
    main()
