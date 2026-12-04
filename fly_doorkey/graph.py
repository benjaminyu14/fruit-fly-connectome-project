"""Extract a recurrent subgraph from annotated MaleCNS v1.0 neurons."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import networkx as nx
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

ROOT = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
ANNOTATIONS = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
WEIGHTS = "connectome-weights-male-cns-v1.0-minconf-0.5.feather"


@contextmanager
def weight_batches(path, sorted_prefix):
    with pa.memory_map(str(path), "r") as source:
        if sorted_prefix:
            if source.read(8) != b"ARROW1\x00\x00":
                raise ValueError("Expected the MaleCNS Feather file header")
            yield iter(pa.ipc.open_stream(source))
        else:
            reader = pa.ipc.open_file(source)
            yield (reader.get_batch(i) for i in range(reader.num_record_batches))


def read_graph(annotations, weights, min_weight, sorted_prefix=False, neuron_classes=("CX",)):
    annotations = feather.read_table(annotations, columns=["bodyId", "class", "status"])
    annotated = annotations.filter(
        pc.and_(pc.is_in(annotations["class"], pa.array(neuron_classes)),
                pc.equal(annotations["status"], "Traced"))
    )
    node_ids = annotated["bodyId"].combine_chunks()
    graph = nx.DiGraph()
    graph.add_nodes_from(sorted(node_ids.to_pylist()))
    previous_weight = float("inf")
    with weight_batches(weights, sorted_prefix) as batches:
        for batch in batches:
            weight_column = batch["weight"]
            if sorted_prefix and (
                weight_column[0].as_py() > previous_weight
                or pc.any(pc.less(
                    weight_column.slice(0, len(weight_column) - 1), weight_column.slice(1)
                )).as_py()
            ):
                raise ValueError("The weights prefix is not sorted in descending order")
            presynaptic = batch["body_pre"]
            postsynaptic = batch["body_post"]
            keep = pc.and_(pc.is_in(presynaptic, node_ids), pc.is_in(postsynaptic, node_ids))
            keep = pc.and_(keep, pc.not_equal(presynaptic, postsynaptic))
            keep = pc.and_(keep, pc.greater_equal(weight_column, min_weight))
            for row in batch.select(["body_pre", "body_post", "weight"]).filter(keep).to_pylist():
                graph.add_edge(row["body_pre"], row["body_post"], weight=row["weight"])
            previous_weight = weight_column[-1].as_py()
            if sorted_prefix and previous_weight < min_weight:
                break
        else:
            if sorted_prefix:
                raise ValueError("The prefix ended before crossing the synapse threshold")
    return graph


def select_recurrent(graph, size):
    reciprocal = [
        (graph[u][v]["weight"] + graph[v][u]["weight"], u, v)
        for u, v in graph.edges if u < v and graph.has_edge(v, u)
    ]
    if not reciprocal:
        raise ValueError("No reciprocal seed pair at this synapse threshold")
    _, first, second = min(reciprocal, key=lambda item: (-item[0], item[1], item[2]))
    selected = {first, second}
    while len(selected) < size:
        incoming = {}
        outgoing = {}
        for node in sorted(selected):
            for candidate, edge in graph[node].items():
                incoming[candidate] = incoming.get(candidate, 0) + edge["weight"]
            for candidate, edge in graph.pred[node].items():
                outgoing[candidate] = outgoing.get(candidate, 0) + edge["weight"]
        candidates = (incoming.keys() & outgoing.keys()) - selected
        if not candidates:
            raise ValueError(f"Subgraph growth stopped at {len(selected)} neurons")
        chosen = min(candidates, key=lambda node: (-(incoming[node] + outgoing[node]), node))
        selected.add(chosen)
    return graph.subgraph(sorted(selected)).copy()


def rewire(graph, seed):
    swapped = graph.copy()
    count = graph.number_of_edges() * 5
    nx.directed_edge_swap(swapped, nswap=count, max_tries=count * 100, seed=seed)
    if (dict(swapped.in_degree()) != dict(graph.in_degree())
            or dict(swapped.out_degree()) != dict(graph.out_degree())
            or nx.number_of_selfloops(swapped)
            or set(swapped.edges) == set(graph.edges)):
        raise ValueError("Rewire failed to produce a distinct degree-preserving graph")
    return swapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations.feather"))
    parser.add_argument("--weights", type=Path, default=Path("data/weights.feather"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--min-weight", type=int, default=5)
    parser.add_argument("--rewire-seed", type=int, default=0)
    parser.add_argument("--neuron-class", action="append", dest="neuron_classes",
                        help="Include this annotation class. Repeat to include more classes.")
    parser.add_argument("--sorted-prefix", action="store_true",
                        help="Use the official weight file prefix through the threshold boundary")
    args = parser.parse_args()
    if args.size < 4 or args.min_weight < 1:
        parser.error("Use at least four neurons and a positive synapse threshold")

    classes = tuple(args.neuron_classes or ("CX",))
    candidates = read_graph(args.annotations, args.weights, args.min_weight, args.sorted_prefix, classes)
    graph = select_recurrent(candidates, args.size)
    rewired = rewire(graph, args.rewire_seed)
    neuron_ids = sorted(graph.nodes)
    indices = {node: i for i, node in enumerate(neuron_ids)}
    edges = sorted(graph.edges)
    report = {
        "dataset": "MaleCNS v1.0",
        "license": "CC BY (see https://male-cns.janelia.org/download/)",
        "sources": [ROOT + ANNOTATIONS, ROOT + WEIGHTS],
        "selection": f"Traced {', '.join(classes)} class; strongest reciprocal pair, then max total weight with "
                     "incoming and outgoing links to the current subset; ties by ascending body ID",
        "min_synapses": args.min_weight,
        "sorted_prefix": args.sorted_prefix,
        "rewire_seed": args.rewire_seed,
        "neuron_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "density": nx.density(graph),
        "fly_scc_count": nx.number_strongly_connected_components(graph),
        "rewire_scc_count": nx.number_strongly_connected_components(rewired),
        "shared_edges": len(set(edges) & set(rewired.edges)),
    }
    manifest = report | {
        "neuron_ids": neuron_ids,
        "fly_edges": [[indices[u], indices[v]] for u, v in edges],
        "fly_synapse_counts": [int(graph[u][v]["weight"]) for u, v in edges],
        "rewired_edges": sorted([indices[u], indices[v]] for u, v in rewired.edges),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(manifest, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
