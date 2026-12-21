"""Audit and summarize adjacent-grid training and transfer."""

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

from .adjacent_study import (
    BASE_TESTS, ROOT, TEST_GAMES, TEST_START, archived_hashes, choose_extension,
    evaluation_dir, final_hashes, runs, schedule_graph, source_dir, targets,
)
from .crossed_study import graph_hashes
from .direct_report import counts
from .direct_study import ENV
from .grid_scaling import INTERVAL, MAX_STEPS, VALIDATION_GAMES, VALIDATION_START
from .study import BUDGET, MAIN_AGENTS, SEEDS, SWAP_SEEDS
from .study_report import COLORS, LABELS, read_episodes, read_json, save_table
from .subgraph_study import WIDTH

EVENTS = ("picked_up_key", "opened_door", "success")
PPO_FIELDS = ("n_envs", "n_steps", "batch_size", "n_epochs", "learning_rate", "gamma",
              "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm")


def audit(root):
    decision = choose_extension(root)
    extension = decision["extension"]
    manifests = {
        "graphs": graph_hashes(("cx",), SWAP_SEEDS),
        "archived-policies": archived_hashes(root),
        "extension": decision,
        "held-out-policies": final_hashes(root, extension),
    }
    for name, value in manifests.items():
        if read_json(root / f"{name}.json") != value:
            raise ValueError(f"Frozen {name} manifest changed")
    oracle = []
    for name in ("base", "extension") if extension == "9x9" else ("base",):
        with (root / f"oracle-{name}.csv").open() as stream:
            oracle.extend(csv.DictReader(stream))
    keys = {(int(r["size"]), r["split"], int(r["layout_seed"])) for r in oracle}
    sizes = (6, 7, 8, 9) if extension == "9x9" else (6, 7, 8)
    expected = {(size, "test", seed) for size in sizes
                for seed in range(TEST_START, TEST_START + TEST_GAMES)}
    expected |= {(size, "validation", seed) for size in sizes[1:]
                 for seed in range(VALIDATION_START, VALIDATION_START + VALIDATION_GAMES)}
    if (keys != expected or len(oracle) != len(keys)
            or not all(0 < int(r["solution_steps"]) <= MAX_STEPS for r in oracle)):
        raise ValueError("Incomplete or invalid layout certificates")
    return manifests, oracle


def load_training(root, extension):
    cases = [("standard", BUDGET, *cell)
             for cell in runs((6, 7, 8, 9) if extension == "9x9" else (6, 7, 8))]
    if extension == "8x8-long":
        cases.extend(("extended", 2 * BUDGET, *cell) for cell in runs((8,)))
    records, validation, strong = [], [], set()
    common_ppo = None
    for kind, budget, size, agent, seed in cases:
        directory = source_dir(root, size, agent, seed, extended=kind == "extended")
        config = read_json(directory / "config.json")
        expected = {"env": ENV, "agent": agent, "seed": seed, "steps": budget, "device": "cpu",
                    "resolved_hidden_size": WIDTH, "novelty": .02, "key_bonus": .10, "door_bonus": .20}
        if size != 6:
            expected |= {"grid_size": size, "max_steps": MAX_STEPS, "eval_every": INTERVAL,
                         "validation_first_seed": VALIDATION_START, "episodes": VALIDATION_GAMES}
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Wrong training settings at {directory}")
        graph = schedule_graph(agent, seed)
        if graph is not None and read_json(directory / "graph.json") != read_json(graph):
            raise ValueError(f"Wrong graph at {directory}")
        with ZipFile(directory / "policy.zip") as archive:
            saved = json.loads(archive.read("data"))
        ppo = {field: saved[field] for field in PPO_FIELDS}
        if saved["num_timesteps"] != budget or (common_ppo is not None and ppo != common_ppo):
            raise ValueError(f"Wrong saved PPO settings at {directory}")
        common_ppo = ppo
        identity = {"training_size": size, "kind": kind, "budget": budget,
                    "agent": agent, "training_seed": seed}
        scores = []
        if size != 6:
            with (directory / "validation.csv").open() as stream:
                steps = range(0, budget + 1, INTERVAL)
                for step, log in zip(steps, csv.DictReader(stream), strict=True):
                    traces = read_episodes(directory / f"validation-{step}.json",
                                          VALIDATION_START, VALIDATION_GAMES)
                    totals = counts(traces)
                    if int(log["steps"]) != step or any(
                        float(log[k]) != totals[k] / VALIDATION_GAMES for k in EVENTS
                    ):
                        raise ValueError(f"Validation log disagrees at {directory}")
                    validation.append(identity | {"steps": step} | totals)
                    scores.append(totals["success"])
            if size == 7 and scores[-1] >= 15:
                strong.add((agent, seed))
        records.append(identity | {"parameters": config["parameters"],
                                   "mean_validation_success": mean(scores) / VALIDATION_GAMES if scores else None,
                                   "final_validation_successes": scores[-1] if scores else None})
    return records, validation, strong, common_ppo


def load_tests(root, extension, strong):
    policies, episodes = [], []
    for spec, path in targets(root, extension):
        source, target, kind, budget, agent, seed = spec
        directory = evaluation_dir(root, spec)
        settings = read_json(directory / "config.json")
        expected = {"env": ENV, "grid_size": target, "max_steps": MAX_STEPS,
                    "episodes": TEST_GAMES, "sample": False, "seed_start": TEST_START,
                    "policy": str(path)}
        if any(settings.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Wrong held-out settings at {directory}")
        with ZipFile(path) as archive:
            if json.loads(archive.read("data"))["num_timesteps"] != budget:
                raise ValueError(f"Held-out policy has wrong step count at {path}")
        traces = read_episodes(directory / "episodes.json", TEST_START, TEST_GAMES)
        if any(row["length"] > MAX_STEPS for row in traces):
            raise ValueError(f"Episode exceeded cap at {directory}")
        identity = {"training_size": source, "test_size": target, "kind": kind,
                    "policy_steps": budget, "agent": agent, "training_seed": seed,
                    "strong_7x7_validation": ((agent, seed) in strong) if source == 7 else None}
        policies.append(identity | counts(traces))
        episodes.extend(identity | {("layout_seed" if k == "seed" else k): v
                                    for k, v in row.items() if k != "actions"} for row in traces)
    return policies, episodes


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("training_size", "test_size", "kind", "policy_steps", "agent"))
        groups.setdefault(key, []).append(row)
    results = []
    for (source, target, kind, budget, agent), selected in groups.items():
        if {r["training_seed"] for r in selected} != set(SEEDS) or len(selected) != len(SEEDS):
            raise ValueError("Missing or duplicate training seed in grouped results")
        totals = {k: sum(row[k] for row in selected) for k in (*EVENTS, "episodes")}
        results.append({"training_size": source, "test_size": target, "kind": kind,
                        "policy_steps": budget, "agent": agent, **totals,
                        "below_10pct": totals["success"] * 10 < totals["episodes"]})
    return results


def paired_scores(rows):
    lookup = {(r["training_size"], r["test_size"], r["agent"], r["training_seed"]): r["success"]
              for r in rows if r["kind"] == "standard"}
    pairs = []
    for source, target in ((6, 7), (7, 8)):
        for agent in MAIN_AGENTS:
            for seed in SEEDS:
                home = lookup[source, source, agent, seed]
                transfer = lookup[source, target, agent, seed]
                direct = lookup[target, target, agent, seed]
                pairs.append({"source": source, "target": target, "agent": agent, "training_seed": seed,
                              "home_successes": home, "transfer_successes": transfer,
                              "direct_successes": direct, "episodes_per_policy": TEST_GAMES,
                              "transfer_minus_direct": (transfer - direct) / TEST_GAMES,
                              "transfer_minus_home": (transfer - home) / TEST_GAMES})
    return pairs


def plot(output, rows):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), layout="constrained")
    for ax, source in zip(axes, (6, 7), strict=True):
        for i, agent in enumerate(MAIN_AGENTS):
            for j, (origin, label) in enumerate(((source, "Transferred"), (source + 1, "Directly trained"))):
                selected = [r for r in rows if (r["training_size"], r["test_size"], r["agent"], r["kind"])
                            == (origin, source + 1, agent, "standard")]
                values = [r["success"] / TEST_GAMES for r in selected]
                x = i + (j - .5) * .28
                ax.bar(x, mean(values), width=.24, color=COLORS[agent], alpha=.42 if j == 0 else .92,
                       hatch="//" if j == 0 else None, label=label if i == 0 else None)
                ax.scatter([x + (k - 2) * .027 for k in range(len(values))], values,
                           color="#233449", s=14, zorder=3)
        ax.set_xticks(range(len(MAIN_AGENTS)), [LABELS[a] for a in MAIN_AGENTS])
        ax.set(title=f"Test on {source + 1}×{source + 1}", ylim=(-.03, 1.10))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e6ec")
    axes[0].set_ylabel("Held-out goal success")
    axes[-1].legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(output / "transfer-comparison.png", dpi=180)
    plt.close(fig)


def plot_extension(output, rows, extension):
    fig, ax = plt.subplots(figsize=(7.6, 4.1), layout="constrained")
    if extension == "9x9":
        conditions = [(size, "standard", BUDGET) for size in (7, 8, 9)]
        labels = [f"{size}×{size}" for size in (7, 8, 9)]
        title = "Direct training on the larger grids"
    else:
        conditions = [(8, "extended", steps) for steps in (BUDGET, 2 * BUDGET)]
        labels = ["131,072 steps", "262,144 steps"]
        title = "Two checkpoints from the same continuous 8×8 training runs"
    for agent in MAIN_AGENTS:
        by_condition = [
            [r["success"] / TEST_GAMES for r in rows
             if (r["training_size"], r["kind"], r["policy_steps"]) == condition
             and r["test_size"] == condition[0] and r["agent"] == agent]
            for condition in conditions
        ]
        x = range(len(conditions))
        for series in zip(*by_condition, strict=True):
            ax.plot(x, series, color=COLORS[agent], alpha=.15, linewidth=1)
        ax.plot(x, [mean(group) for group in by_condition], "o-", color=COLORS[agent],
                label=LABELS[agent], linewidth=2)
    ax.set(ylim=(-.03, 1.05), ylabel="Held-out goal success", title=title)
    ax.set_xticks(range(len(conditions)), labels)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#e0e6ec")
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(output / "extension.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    manifests, oracle = audit(root)
    extension = manifests["extension"]["extension"]
    runs_data, validation, strong, ppo = load_training(root, extension)
    policies, episodes = load_tests(root, extension, strong)
    summary = summarize(policies)
    transferable = [r for r in policies if r["training_size"] == 7 and r["test_size"] == 8
                    and r["strong_7x7_validation"]]
    subset = []
    for agent in MAIN_AGENTS:
        selected = [r for r in transferable if r["agent"] == agent]
        subset.append({"agent": agent, "policies": len(selected),
                       **{key: sum(r[key] for r in selected) for key in (*EVENTS, "episodes")}})
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("training-runs", runs_data), ("validation", validation),
                       ("held-out", policies), ("held-out-episodes", episodes),
                       ("summary", summary), ("paired-transfer", paired_scores(policies)),
                       ("strong-source-transfer", subset), ("oracle", oracle)):
        save_table(args.output / f"{name}.csv", rows)
    for name, data in (("ppo-settings", ppo), *manifests.items()):
        (args.output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    plot(args.output, policies)
    plot_extension(args.output, policies, extension)


if __name__ == "__main__":
    main()
