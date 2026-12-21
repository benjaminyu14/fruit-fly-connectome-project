"""Train and evaluate the adjacent-grid DoorKey protocol."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from .crossed_study import FAMILIES, freeze, graph_hashes, graph_path
from .direct_study import ENV, training_args
from .env import make_env
from .grid_scaling import INTERVAL, MAX_STEPS, VALIDATION_GAMES, VALIDATION_START, shortest_solution
from .study import BUDGET, MAIN_AGENTS, SEEDS, SWAP_SEEDS, command
from .study_report import read_episodes, read_json, save_table
from .subgraph_study import WIDTH

ROOT = Path("runs/adjacent-grid")
SWEEP = Path("runs/grid-scaling")
TEST_START, TEST_GAMES = 10_000_000, 64
BASE_TESTS = ((6, 6), (6, 7), (7, 7), (7, 8), (8, 8))


def runs(sizes):
    return [(size, agent, seed) for size in sizes for seed in SEEDS for agent in MAIN_AGENTS]


def schedule_graph(agent, seed):
    if agent == "gru":
        return None
    swap = SWAP_SEEDS[SEEDS.index(seed)] if agent == "rewire" else None
    return graph_path("cx", swap).resolve()


def source_dir(root, size, agent, seed, extended=False):
    if extended:
        return root / "8x8-long" / f"{agent}-{seed}"
    if size == 6:
        return FAMILIES["cx"][1].resolve() / str(WIDTH) / f"{agent}-{seed}"
    if size == 7 and seed in SEEDS[:3]:
        return SWEEP.resolve() / "7x7" / f"{agent}-{seed}"
    return root / f"{size}x{size}" / f"{agent}-{seed}"


def training_complete(directory, budget):
    path = directory / "validation.csv"
    if not path.is_file() or not (directory / "policy.zip").is_file():
        return False
    with path.open() as stream:
        steps = tuple(int(row["steps"]) for row in csv.DictReader(stream))
    return steps == tuple(range(0, budget + 1, INTERVAL)) and (
        budget == BUDGET or (directory / f"policy-{BUDGET}.zip").is_file()
    )


def train(root, size, agent, seed, budget=BUDGET):
    args = training_args(WIDTH, agent, seed)
    for option, value in (("--steps", budget), ("--eval-every", INTERVAL),
                          ("--episodes", VALIDATION_GAMES),
                          ("--validation-seed-start", VALIDATION_START)):
        args[args.index(option) + 1] = str(value)
    args += ["--grid-size", str(size), "--max-steps", str(MAX_STEPS), "--skip-demo"]
    if budget > BUDGET:
        args += ["--save-at", str(BUDGET)]
    graph = schedule_graph(agent, seed)
    if graph is not None:
        args += ["--graph", str(graph)]
    command(root, source_dir(root, size, agent, seed, extended=budget > BUDGET), args,
            partial(training_complete, budget=budget))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archived_hashes(root):
    old_6 = read_json(FAMILIES["cx"][1] / "held-out-policies.json")
    old_7 = read_json(SWEEP / "held-out-policies.json")
    hashes = {}
    for size, agent, seed in runs((6, 7)):
        if size == 7 and seed not in SEEDS[:3]:
            continue
        directory = source_dir(root, size, agent, seed)
        value = digest(directory / "policy.zip")
        expected = (old_6[f"direct/{WIDTH}/{agent}-{seed}"] if size == 6
                    else old_7[f"7/{agent}/{seed}"])
        if value != expected:
            raise ValueError(f"Archived policy changed: {directory}")
        hashes[f"{size}/{agent}/{seed}"] = value
    return hashes


def choose_extension(root):
    totals = dict.fromkeys(MAIN_AGENTS, 0)
    for size, agent, seed in runs((8,)):
        source = source_dir(root, size, agent, seed)
        if not training_complete(source, BUDGET):
            raise ValueError(f"Incomplete 8×8 run at {source}")
        final = read_episodes(source / f"validation-{BUDGET}.json",
                              VALIDATION_START, VALIDATION_GAMES)
        totals[agent] += sum(row["success"] for row in final)
    return {
        "final_8x8_validation_successes": totals,
        "validation_episodes_per_agent": len(SEEDS) * VALIDATION_GAMES,
        "threshold_successes": 8,
        "extension": "9x9" if max(totals.values()) >= 8 else "8x8-long",
    }


def certify_layouts(root, sizes, name):
    path = root / f"oracle-{name}.csv"
    if path.exists():
        return
    records = []
    for size in sizes:
        env = make_env(ENV, size=size, max_steps=MAX_STEPS)
        try:
            for split, start, games in (
                ("validation", VALIDATION_START, VALIDATION_GAMES),
                ("test", TEST_START, TEST_GAMES),
            ):
                if size == 6 and split == "validation":
                    continue
                for seed in range(start, start + games):
                    actions = shortest_solution(env, seed)
                    env.reset(seed=seed)
                    for action in actions:
                        _, _, terminated, _, info = env.step(int(action))
                    if len(actions) > MAX_STEPS or not terminated or not info["success"]:
                        raise ValueError(f"Layout certificate failed on {size}×{size} seed {seed}")
                    records.append({"size": size, "split": split,
                                    "layout_seed": seed, "solution_steps": len(actions)})
        finally:
            env.close()
    save_table(path, records)


def targets(root, extension):
    tests = list(BASE_TESTS)
    if extension == "9x9":
        tests.append((9, 9))
    for size, target in tests:
        for _, agent, seed in runs((size,)):
            policy = source_dir(root, size, agent, seed) / "policy.zip"
            yield (size, target, "standard", BUDGET, agent, seed), policy
    if extension == "8x8-long":
        for _, agent, seed in runs((8,)):
            directory = source_dir(root, 8, agent, seed, extended=True)
            for budget, filename in ((BUDGET, f"policy-{BUDGET}.zip"), (2 * BUDGET, "policy.zip")):
                yield (8, 8, "extended", budget, agent, seed), directory / filename


def evaluation_dir(root, spec):
    source, target, kind, budget, agent, seed = spec
    return root / "held-out" / f"{source}-to-{target}-{kind}-{budget}" / f"{agent}-{seed}"


def evaluate(root, spec, policy):
    target = spec[1]
    output = evaluation_dir(root, spec)
    args = [
        "evaluate", "--env", ENV, "--policy", str(policy), "--episodes", str(TEST_GAMES),
        "--seed-start", str(TEST_START), "--grid-size", str(target),
        "--max-steps", str(MAX_STEPS), "--skip-demo",
    ]
    command(root, output, args, evaluation_complete)


def evaluation_complete(directory):
    path = directory / "episodes.json"
    return path.is_file() and len(read_json(path)) == TEST_GAMES


def final_hashes(root, extension):
    for size, agent, seed in runs((7, 8, 9) if extension == "9x9" else (7, 8)):
        if not training_complete(source_dir(root, size, agent, seed), BUDGET):
            raise ValueError(f"Missing completed training for {size}×{size} {agent} {seed}")
    if extension == "8x8-long":
        for _, agent, seed in runs((8,)):
            if not training_complete(source_dir(root, 8, agent, seed, extended=True), 2 * BUDGET):
                raise ValueError(f"Missing continuous 8×8 training for {agent} {seed}")
    return {str(evaluation_dir(root, spec).relative_to(root)): digest(path)
            for spec, path in targets(root, extension)}


def finish(futures):
    for future in as_completed(futures):
        future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / ".matplotlib").mkdir(exist_ok=True)
    freeze(root / "graphs.json", graph_hashes(("cx",), SWAP_SEEDS))
    freeze(root / "archived-policies.json", archived_hashes(root))
    certify_layouts(root, (6, 7, 8), "base")
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.phase == "train":
            finish([pool.submit(train, root, *cell) for cell in runs((8, 7))
                    if cell[0] == 8 or cell[2] not in SEEDS[:3]])
        decision = choose_extension(root)
        freeze(root / "extension.json", decision)
        extension = decision["extension"]
        if extension == "9x9":
            certify_layouts(root, (9,), "extension")
        if args.phase == "train":
            size, budget = (9, BUDGET) if extension == "9x9" else (8, 2 * BUDGET)
            finish([pool.submit(train, root, *cell, budget=budget) for cell in runs((size,))])
        else:
            freeze(root / "held-out-policies.json", final_hashes(root, extension))
            finish([pool.submit(evaluate, root, spec, path) for spec, path in targets(root, extension)])


if __name__ == "__main__":
    main()
