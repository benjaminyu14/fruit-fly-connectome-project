"""Run the fixed DoorKey replication protocol in study/protocol.md."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time_ns

import networkx as nx

from .graph import rewire

SEEDS = (1101, 2202, 3303, 4404, 5505)
SWAP_SEEDS = (701, 702, 703, 704, 705)
MAIN_AGENTS = ("fly", "rewire", "gru")
CONDITIONS = (*MAIN_AGENTS, "gru-novelty")
BUDGET = 131072
INTERVAL = 16384
CHECKPOINTS = tuple(range(0, BUDGET + 1, INTERVAL))
VALIDATION_EPISODES = 32
HELD_OUT_EPISODES = 64
HELD_OUT = (("5x5", 2_000_000), ("6x6", 3_000_000))
GRAPH = Path("graphs/malecns-cx128.json")


def run_dir(root, condition, seed):
    return root / f"{condition}-{seed}"


def prepare_rewires(root, graph_path=GRAPH):
    manifest = json.loads(graph_path.read_text())
    graph = nx.DiGraph()
    graph.add_nodes_from(range(len(manifest["neuron_ids"])))
    graph.add_edges_from(manifest["fly_edges"])
    hashes = set()
    for seed in SWAP_SEEDS:
        control = rewire(graph, seed)
        edges = sorted([source, target] for source, target in control.edges)
        digest = hashlib.sha256(json.dumps(edges, separators=(",", ":")).encode()).hexdigest()
        if digest in hashes:
            raise ValueError("Two swap seeds produced an identical graph")
        hashes.add(digest)
        record = manifest | {
            "rewire_seed": seed,
            "rewired_edges": edges,
            "rewire_scc_count": nx.number_strongly_connected_components(control),
            "shared_edges": len(set(graph.edges) & set(control.edges)),
            "rewire_sha256": digest,
        }
        path = root / f"rewire-{seed}.json"
        payload = json.dumps(record, indent=2)
        if path.exists() and path.read_text() != payload:
            raise ValueError(f"Existing graph differs from generated graph: {path}")
        if not path.exists():
            path.write_text(payload)


def training_complete(directory):
    required = ("policy.zip", "rollout.gif", "validation.csv")
    if not all((directory / name).is_file() for name in required):
        return False
    with (directory / "validation.csv").open() as stream:
        steps = tuple(int(row["steps"]) for row in csv.DictReader(stream))
    return steps == CHECKPOINTS


def command(root, directory, arguments, complete):
    if directory.exists():
        if complete(directory):
            print(f"Verified existing {directory}", flush=True)
            return
        raise RuntimeError(f"Incomplete output at {directory}. Preserve it before retrying.")
    logfile = root / "logs" / f"{directory.parent.name}-{directory.name}-{time_ns()}.log"
    env = os.environ | {"MPLCONFIGDIR": str(root / ".matplotlib"), "OPENBLAS_NUM_THREADS": "1"}
    args = [sys.executable, "-m", "fly_doorkey.experiment", *arguments, "--output", str(directory)]
    print(f"Starting {directory}", flush=True)
    with logfile.open("w") as stream:
        result = subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode or not complete(directory):
        raise RuntimeError(f"Run incomplete at {directory}. See {logfile}")
    print(f"Finished {directory}", flush=True)


def train(root, condition, seed):
    agent = "gru" if condition == "gru-novelty" else condition
    args = [
        "train", "--agent", agent, "--seed", str(seed), "--steps", str(BUDGET),
        "--eval-every", str(INTERVAL), "--episodes", str(VALIDATION_EPISODES),
        "--device", "cpu", "--novelty", "0.02",
    ]
    if condition != "gru-novelty":
        args += ["--key-bonus", "0.10", "--door-bonus", "0.20"]
    if agent == "fly":
        args += ["--graph", str(GRAPH)]
    if agent == "rewire":
        swap_seed = SWAP_SEEDS[SEEDS.index(seed)]
        args += ["--graph", str(root / f"rewire-{swap_seed}.json")]
    command(root, run_dir(root, condition, seed), args, training_complete)


def evaluation_complete(directory):
    path = directory / "episodes.json"
    return (
        path.is_file() and (directory / "rollout.gif").is_file()
        and len(json.loads(path.read_text())) == HELD_OUT_EPISODES
    )


def evaluate(root, agent, seed, grid, layout_seed):
    directory = run_dir(root, agent, seed)
    args = [
        "evaluate", "--policy", str(directory / "policy.zip"),
        "--episodes", str(HELD_OUT_EPISODES), "--seed-start", str(layout_seed),
        "--env", f"MiniGrid-DoorKey-{grid}-v0",
    ]
    command(root, directory / f"held-out-{grid}", args, evaluation_complete)


def policy_hashes(root):
    hashes = {}
    for seed in SEEDS:
        for agent in MAIN_AGENTS:
            policy = run_dir(root, agent, seed) / "policy.zip"
            with policy.open("rb") as stream:
                hashes[policy.parent.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--root", type=Path, default=Path("runs/replication"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / ".matplotlib").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.phase == "train":
            prepare_rewires(root)
            futures = [pool.submit(train, root, condition, seed)
                       for seed in SEEDS for condition in CONDITIONS]
        else:
            missing = [run_dir(root, condition, seed) for seed in SEEDS for condition in CONDITIONS
                       if not training_complete(run_dir(root, condition, seed))]
            if missing:
                raise RuntimeError(f"Finish all scheduled training before held-out evaluation: {missing}")
            path = root / "held-out-policies.json"
            hashes = policy_hashes(root)
            if path.exists():
                if json.loads(path.read_text()) != hashes:
                    raise ValueError("A final checkpoint changed after held-out evaluation began")
            else:
                with path.open("x") as stream:
                    json.dump(hashes, stream, indent=2)
            futures = [pool.submit(evaluate, root, agent, seed, grid, layout_seed)
                       for seed in SEEDS for agent in MAIN_AGENTS
                       for grid, layout_seed in HELD_OUT]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
