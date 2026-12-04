"""Repeat 6×6 DoorKey with the fixed 256-neuron mushroom-body subgraph."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .direct_study import (
    DEFAULT_ROOT as REFERENCE_ROOT, GRAPHS, cells, direct_dir, evaluate, final_policy_hashes, train,
)
from .study import MAIN_AGENTS, prepare_rewires

WIDTH = 256
MASK_AGENTS = ("fly", "rewire")
MB_GRAPH = Path("graphs/malecns-mb256.json")
MB_GRAPHS = {WIDTH: MB_GRAPH}
CX_GRAPHS = {WIDTH: GRAPHS[WIDTH]}
DEFAULT_ROOT = Path("runs/second-subgraph")
TEST_START = 6_000_000


def targets(root):
    for family, source_root, agents in (
        ("mb", root, MASK_AGENTS), ("reference", REFERENCE_ROOT.resolve(), MAIN_AGENTS),
    ):
        for width, agent, seed in cells(MB_GRAPHS, agents):
            source = direct_dir(source_root, width, agent, seed)
            output = root / f"{family}-held-out" / source.name
            yield f"{family}/{width}/{source.name}", source, output


def frozen_policies(evaluation_targets):
    hashes = final_policy_hashes(evaluation_targets)
    prior = json.loads((REFERENCE_ROOT / "held-out-policies.json").read_text())
    for key, digest in hashes.items():
        if key.startswith("reference/"):
            previous_key = key.replace("reference/", "direct/", 1)
            if prior[previous_key] != digest:
                raise ValueError(f"Reference policy changed: {key}")
    return hashes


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
            mb = json.loads(MB_GRAPH.read_text())
            cx = json.loads(GRAPHS[WIDTH].read_text())
            if len(mb["neuron_ids"]) != WIDTH or set(mb["neuron_ids"]) & set(cx["neuron_ids"]):
                raise ValueError("Expected 256 mushroom-body neurons disjoint from the CX graph")
            directory = root / str(WIDTH)
            directory.mkdir(exist_ok=True)
            prepare_rewires(directory, MB_GRAPH)
            futures = [pool.submit(train, root, *cell, graph_path=MB_GRAPH)
                       for cell in cells(MB_GRAPHS, MASK_AGENTS)]
        else:
            evaluation_targets = list(targets(root))
            hashes = frozen_policies(evaluation_targets)
            path = root / "held-out-policies.json"
            if path.exists():
                if json.loads(path.read_text()) != hashes:
                    raise ValueError("A policy changed after held-out evaluation began")
            else:
                with path.open("x") as stream:
                    json.dump(hashes, stream, indent=2)
            futures = [pool.submit(evaluate, root, source, output, TEST_START)
                       for _, source, output in evaluation_targets]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
