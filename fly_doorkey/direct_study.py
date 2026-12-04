"""Run the fixed direct 6×6 study recorded in study/direct-6x6/protocol.md."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .study import (
    BUDGET, GRAPH, HELD_OUT_EPISODES, INTERVAL, MAIN_AGENTS, SEEDS, SWAP_SEEDS,
    VALIDATION_EPISODES, command, evaluation_complete, prepare_rewires, run_dir,
    training_complete,
)

GRAPHS = {128: GRAPH, 256: Path("graphs/malecns-cx256.json")}
ENV = "MiniGrid-DoorKey-6x6-v0"
VALIDATION_START = 4_000_000
TEST_START = 5_000_000
DEFAULT_ROOT = Path("runs/direct-6x6")
TRANSFER_ROOT = Path("runs/replication")


def cells(graphs=GRAPHS, agents=MAIN_AGENTS):
    return [(width, agent, seed) for width in graphs for seed in SEEDS for agent in agents]


def direct_dir(root, width, agent, seed):
    return run_dir(root / str(width), agent, seed)


def prepare_graphs(root):
    small, large = [json.loads(path.read_text()) for path in GRAPHS.values()]

    def anatomical_edges(manifest):
        ids = manifest["neuron_ids"]
        return {(ids[u], ids[v]): synapses for (u, v), synapses in zip(
            manifest["fly_edges"], manifest["fly_synapse_counts"], strict=True
        )}

    ids = set(small["neuron_ids"])
    if not ids < set(large["neuron_ids"]):
        raise ValueError("Expected the 128-node graph to be nested in the 256-node graph")
    if anatomical_edges(small) != {
        (u, v): weight for (u, v), weight in anatomical_edges(large).items() if u in ids and v in ids
    }:
        raise ValueError("The larger graph changed edges between the original neurons")

    for width, graph_path in GRAPHS.items():
        directory = root / str(width)
        directory.mkdir(exist_ok=True)
        prepare_rewires(directory, graph_path)


def training_args(width, agent, seed):
    return [
        "train", "--env", ENV, "--agent", agent, "--seed", str(seed), "--steps", str(BUDGET),
        "--eval-every", str(INTERVAL), "--episodes", str(VALIDATION_EPISODES),
        "--validation-seed-start", str(VALIDATION_START), "--device", "cpu",
        "--novelty", "0.02", "--key-bonus", "0.10", "--door-bonus", "0.20",
        "--hidden-size", str(width),
    ]


def train(root, width, agent, seed, graph_path=None):
    args = training_args(width, agent, seed)
    if agent == "fly":
        args += ["--graph", str(graph_path or GRAPHS[width])]
    if agent == "rewire":
        swap_seed = SWAP_SEEDS[SEEDS.index(seed)]
        args += ["--graph", str(root / str(width) / f"rewire-{swap_seed}.json")]
    command(root, direct_dir(root, width, agent, seed), args, training_complete)


def evaluation_targets(root):
    for width, agent, seed in cells():
        directory = direct_dir(root, width, agent, seed)
        yield f"direct/{width}/{agent}-{seed}", directory, directory / "held-out-6x6"
    for seed in SEEDS:
        for agent in MAIN_AGENTS:
            source = run_dir(TRANSFER_ROOT.resolve(), agent, seed)
            output = run_dir(root / "transfer-128", agent, seed)
            yield f"transfer/128/{agent}-{seed}", source, output


def final_policy_hashes(targets):
    hashes = {}
    for key, source, _ in targets:
        if not training_complete(source):
            raise ValueError(f"Incomplete training at {source}")
        with (source / "policy.zip").open("rb") as stream:
            hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def evaluate(root, source, output, test_start=TEST_START):
    args = [
        "evaluate", "--policy", str(source / "policy.zip"), "--episodes", str(HELD_OUT_EPISODES),
        "--seed-start", str(test_start), "--env", ENV,
    ]
    command(root, output, args, evaluation_complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / ".matplotlib").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.phase == "train":
            prepare_graphs(root)
            futures = [pool.submit(train, root, *cell) for cell in cells()]
        else:
            targets = list(evaluation_targets(root))
            hashes = final_policy_hashes(targets)
            path = root / "held-out-policies.json"
            if path.exists():
                if json.loads(path.read_text()) != hashes:
                    raise ValueError("A final policy changed after held-out evaluation began")
            else:
                with path.open("x") as stream:
                    json.dump(hashes, stream, indent=2)
            futures = [pool.submit(evaluate, root, source, output) for _, source, output in targets]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
