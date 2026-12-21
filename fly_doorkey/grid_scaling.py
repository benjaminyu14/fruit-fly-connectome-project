"""Run the fixed larger-grid DoorKey study."""

import argparse
import csv
import hashlib
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.actions import Actions

from .crossed_study import FAMILIES, graph_path, graph_hashes, freeze
from .direct_study import ENV, training_args
from .env import make_env
from .study import BUDGET, MAIN_AGENTS, SEEDS, command
from .study_report import save_table
from .subgraph_study import WIDTH

SIZES = (6, 7, 10, 20)
TRAIN_SEEDS = SEEDS[:3]
SWAPS = (701, 702, 703)
INTERVAL = 32_768
CHECKPOINTS = tuple(range(0, BUDGET + 1, INTERVAL))
VALIDATION_START, VALIDATION_GAMES = 8_000_000, 16
TEST_START, TEST_GAMES = 9_000_000, 32
MAX_STEPS = 360
ROOT = Path("runs/grid-scaling")


def cells():
    for size in SIZES:
        for seed in TRAIN_SEEDS:
            for agent in MAIN_AGENTS:
                yield size, agent, seed


def source_dir(root, size, agent, seed):
    if size == 6:
        return FAMILIES["cx"][1].resolve() / str(WIDTH) / f"{agent}-{seed}"
    return root / f"{size}x{size}" / f"{agent}-{seed}"


def scheduled_graph(agent, seed):
    if agent == "gru":
        return None
    swap = SWAPS[TRAIN_SEEDS.index(seed)] if agent == "rewire" else None
    return graph_path("cx", swap)


def shortest_solution(env, seed):
    env.reset(seed=seed)
    base = env.unwrapped
    start = (*map(int, base.agent_pos), int(base.agent_dir), False, False)
    parents = {start: (None, None)}
    frontier = deque([start])
    while frontier:
        state = frontier.popleft()
        x, y, direction, key, door = state
        item = base.grid.get(x, y)
        if item is not None and item.type == "goal":
            actions = []
            while parents[state][0] is not None:
                state, action = parents[state]
                actions.append(action)
            return actions[::-1]
        dx, dy = map(int, DIR_TO_VEC[direction])
        nx, ny = x + dx, y + dy
        ahead = base.grid.get(nx, ny)
        kind = ahead.type if ahead is not None else None
        moves = [
            (Actions.left, (x, y, (direction - 1) % 4, key, door)),
            (Actions.right, (x, y, (direction + 1) % 4, key, door)),
        ]
        if kind is None or kind == "goal" or (kind == "door" and door) or (kind == "key" and key):
            moves.append((Actions.forward, (nx, ny, direction, key, door)))
        if kind == "key" and not key:
            moves.append((Actions.pickup, (x, y, direction, True, door)))
        if kind == "door" and key and not door:
            moves.append((Actions.toggle, (x, y, direction, key, True)))
        for action, next_state in moves:
            if next_state not in parents:
                parents[next_state] = state, action
                frontier.append(next_state)
    raise ValueError(f"Planner could not solve seed {seed}")


def certify_layouts(root):
    path = root / "oracle.csv"
    if path.exists():
        return
    records = []
    for size in SIZES:
        env = make_env(ENV, size=size, max_steps=MAX_STEPS)
        try:
            for split, start, count in (
                ("validation", VALIDATION_START, VALIDATION_GAMES),
                ("test", TEST_START, TEST_GAMES),
            ):
                if size == 6 and split == "validation":
                    continue
                for seed in range(start, start + count):
                    actions = shortest_solution(env, seed)
                    if len(actions) > MAX_STEPS:
                        raise ValueError(f"{size}×{size} seed {seed} exceeds the episode cap")
                    env.reset(seed=seed)
                    for action in actions:
                        _, _, terminated, truncated, info = env.step(int(action))
                    if not terminated or not info["success"]:
                        raise ValueError(f"Planner replay failed on {size}×{size} seed {seed}")
                    records.append({"size": size, "split": split,
                                    "layout_seed": seed, "solution_steps": len(actions)})
        finally:
            env.close()
    save_table(path, records)


def training_complete(directory):
    path = directory / "validation.csv"
    if not (directory / "policy.zip").is_file() or not path.is_file():
        return False
    with path.open() as stream:
        return tuple(int(row["steps"]) for row in csv.DictReader(stream)) == CHECKPOINTS


def train(root, size, agent, seed):
    args = training_args(WIDTH, agent, seed)
    args[args.index("--eval-every") + 1] = str(INTERVAL)
    args[args.index("--episodes") + 1] = str(VALIDATION_GAMES)
    args[args.index("--validation-seed-start") + 1] = str(VALIDATION_START)
    args += ["--grid-size", str(size), "--max-steps", str(MAX_STEPS), "--skip-demo"]
    graph = scheduled_graph(agent, seed)
    if graph is not None:
        args += ["--graph", str(graph.resolve())]
    command(root, source_dir(root, size, agent, seed), args, training_complete)


def evaluate(root, size, agent, seed):
    directory = source_dir(root, size, agent, seed)
    output = root / "held-out" / f"{size}x{size}" / f"{agent}-{seed}"
    args = [
        "evaluate", "--env", ENV, "--policy", str(directory / "policy.zip"),
        "--episodes", str(TEST_GAMES), "--seed-start", str(TEST_START),
        "--grid-size", str(size), "--max-steps", str(MAX_STEPS), "--skip-demo",
    ]
    command(root, output, args, evaluation_complete)


def evaluation_complete(directory):
    path = directory / "episodes.json"
    return path.is_file() and len(json.loads(path.read_text())) == TEST_GAMES


def final_hashes(root):
    archive = json.loads((FAMILIES["cx"][1] / "held-out-policies.json").read_text())
    hashes = {}
    for size, agent, seed in cells():
        source = source_dir(root, size, agent, seed)
        if size != 6 and not training_complete(source):
            raise ValueError(f"Missing completed run at {source}")
        with (source / "policy.zip").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if size == 6 and digest != archive[f"direct/{WIDTH}/{agent}-{seed}"]:
            raise ValueError(f"Archived 6×6 policy changed: {source}")
        hashes[f"{size}/{agent}/{seed}"] = digest
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / ".matplotlib").mkdir(exist_ok=True)
    freeze(root / "graphs.json", {k: v for k, v in graph_hashes().items() if k.startswith("cx/")})
    certify_layouts(root)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.phase == "train":
            futures = [pool.submit(train, root, *cell) for cell in cells() if cell[0] != 6]
        else:
            freeze(root / "held-out-policies.json", final_hashes(root))
            futures = [pool.submit(evaluate, root, *cell) for cell in cells()]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
