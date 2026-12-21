"""Run crossed graph and training seeds for the two fixed 256-neuron masks."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .direct_study import direct_dir, evaluate, final_policy_hashes, training_args
from .study import SEEDS, command, training_complete
from .subgraph_study import CX_GRAPHS, MB_GRAPH, WIDTH

FAMILIES = {
    "cx": (CX_GRAPHS[WIDTH], Path("runs/direct-6x6"), "reference"),
    "mb": (MB_GRAPH, Path("runs/second-subgraph"), "mb"),
}
SWAPS = (701, 702, 703)
TEST_START = 7_000_000
DEFAULT_ROOT = Path("runs/crossed-rewires")


def cells():
    return [(family, swap, seed) for family in FAMILIES for seed in SEEDS
            for swap in (None, *SWAPS)]


def is_archived(swap, seed):
    return swap is None or seed == SEEDS[SWAPS.index(swap)]


def graph_path(family, swap):
    biological, previous, _ = FAMILIES[family]
    return biological if swap is None else previous / str(WIDTH) / f"rewire-{swap}.json"


def run_name(swap, seed):
    return f"fly-{seed}" if swap is None else f"rewire-{swap}-{seed}"


def source_dir(root, family, swap, seed):
    if is_archived(swap, seed):
        return direct_dir(FAMILIES[family][1].resolve(), WIDTH, "fly" if swap is None else "rewire", seed)
    return root / family / run_name(swap, seed)


def key(family, swap, seed):
    return f"{family}/{WIDTH}/{run_name(swap, seed)}"


def evaluation_targets(root):
    for family, swap, seed in cells():
        yield (key(family, swap, seed), source_dir(root, family, swap, seed),
               root / "held-out" / family / run_name(swap, seed))


def graph_hashes(families=FAMILIES, swaps=SWAPS):
    hashes = {}
    for family in families:
        fly_path = graph_path(family, None)
        fly = json.loads(fly_path.read_text())
        hashes[f"{family}/fly"] = hashlib.sha256(fly_path.read_bytes()).hexdigest()
        fly_edges = set(map(tuple, fly["fly_edges"]))
        degrees = [Counter(edge[i] for edge in fly_edges) for i in (0, 1)]
        seen = {frozenset(fly_edges)}
        for swap in swaps:
            path = graph_path(family, swap)
            manifest = json.loads(path.read_text())
            edges = manifest["rewired_edges"]
            edge_set = frozenset(map(tuple, edges))
            digest = hashlib.sha256(json.dumps(edges, separators=(",", ":")).encode()).hexdigest()
            if (manifest["rewire_seed"] != swap or manifest["rewire_sha256"] != digest
                    or manifest["neuron_ids"] != fly["neuron_ids"]
                    or set(map(tuple, manifest["fly_edges"])) != fly_edges
                    or len(edges) != len(edge_set) or len(edges) != len(fly_edges)
                    or any(source == target for source, target in edges)
                    or any(Counter(edge[i] for edge in edges) != degrees[i] for i in (0, 1))
                    or edge_set in seen):
                raise ValueError(f"Invalid or repeated rewire: {path}")
            seen.add(edge_set)
            hashes[f"{family}/rewire-{swap}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def verify_archived(root):
    archived = json.loads(Path("runs/second-subgraph/held-out-policies.json").read_text())
    checked = {}
    for family, swap, seed in cells():
        if not is_archived(swap, seed):
            continue
        source = source_dir(root, family, swap, seed)
        code = key(family, swap, seed)
        prior_key = f"{FAMILIES[family][2]}/{WIDTH}/{source.name}"
        digest = final_policy_hashes([(code, source, None)])[code]
        if digest != archived[prior_key]:
            raise ValueError(f"Archived checkpoint changed: {source}")
        actual = json.loads((source / "graph.json").read_text())
        expected = json.loads(graph_path(family, swap).read_text())
        if actual != expected:
            raise ValueError(f"Archived graph differs from the scheduled graph: {source}")
        checked[code] = digest
    return checked


def freeze(path, values):
    if path.exists():
        if json.loads(path.read_text()) != values:
            raise ValueError(f"Values differ from frozen manifest: {path}")
    else:
        with path.open("x") as stream:
            json.dump(values, stream, indent=2)


def train(root, family, swap, seed):
    args = training_args(WIDTH, "rewire", seed)
    args += ["--graph", str(graph_path(family, swap))]
    command(root, source_dir(root, family, swap, seed), args, training_complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / ".matplotlib").mkdir(exist_ok=True)
    freeze(root / "graphs.json", graph_hashes())
    freeze(root / "archived-policies.json", verify_archived(root))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.phase == "train":
            futures = [pool.submit(train, root, family, swap, seed)
                       for family, swap, seed in cells() if not is_archived(swap, seed)]
        else:
            targets = list(evaluation_targets(root))
            freeze(root / "held-out-policies.json", final_policy_hashes(targets))
            futures = [pool.submit(evaluate, root, source, output, TEST_START)
                       for _, source, output in targets]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
