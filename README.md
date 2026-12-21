# Fruit-fly connectome wiring for MiniGrid

This project compares recurrent PPO agents on partially observed DoorKey. The three policies use a GRU, a directed MaleCNS central-complex subgraph, or a directed rewire that preserves each neuron's incoming and outgoing degrees. The observation encoder and policy/value head designs are shared across experiments. The comparisons match hidden width (128 units). See each run's configuration for its parameter count.

[Five-seed replication results](study/results/README.md) · [Pilot checkpoint and rollout](checkpoint/README.md)

## Run the pilot

Use Python 3.11. The runs use CPU by default. Pass `--device cuda` on a machine with CUDA-capable PyTorch.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m fly_doorkey.experiment random --output runs/random
python -m fly_doorkey.experiment train --output runs/gru-sparse
python -m fly_doorkey.experiment train --output runs/gru-novelty --novelty 0.02
for pilot in gru-sparse gru-novelty; do
  python -m fly_doorkey.experiment evaluate --policy "runs/$pilot/policy.zip" \
    --sample --output "runs/$pilot/sampled"
done

for agent in gru fly rewire; do
  graph_args=()
  if [ "$agent" != gru ]; then
    graph_args=(--graph graphs/malecns-cx128.json)
  fi
  python -m fly_doorkey.experiment train --agent "$agent" "${graph_args[@]}" \
    --output "runs/$agent-milestones" --steps 131072 --eval-every 16384 \
    --novelty 0.02 --key-bonus 0.1 --door-bonus 0.2
done
```

DoorKey-5x5 observations encode the agent's local tiles and orientation. PPO learns from rollouts while tracking recurrent state across steps and resetting it at episode boundaries. The masked cores use a trainable weight for each directed edge in each of the policy and value networks. The synapse count selects edges, and each permitted weight is learned.

The optional novelty bonus pays once for each newly entered cell per episode after reset. The environment uses the true cell coordinates to compute this reward. The agent receives its usual local observation and the reward signal. Key pickup and door opening can also pay one-time bonuses. Evaluate with all bonuses off. Greedy validation uses the same 32 layout seeds (1000000 through 1000031) for all pilots. Training seeds start from 0 by default. Reserve a separate seed set for the final evaluation.

A run writes a per-environment training monitor CSV, validation metrics and action traces, a saved policy, and a full-grid demonstration GIF. The GIF shows the environment from an observer's view.
The `runs/` directory is local experiment output. The checkpoint folder keeps a compact snapshot of the pilot results in Git.

## Run the five-seed replication

The [replication protocol](study/protocol.md) fixes the training seeds, reward conditions, validation metrics, and held-out layouts. From the same Python environment, run:

```sh
python -m fly_doorkey.study train --jobs 6
python -m fly_doorkey.study evaluate --jobs 6
python -m fly_doorkey.study_report --output study/rebuilt-results
```

The runner writes configs, graph manifests, raw action traces, policy checkpoints, and process logs under `runs/replication/`. Use `--root` consistently across the three commands to start a separate replication. The first held-out evaluation records hashes of the final checkpoints.

## Train directly on 6×6

See the [direct-training results](study/direct-6x6/results/README.md) for both widths.

The [direct-training protocol](study/direct-6x6/protocol.md) runs the three architectures at 128 and 256 recurrent units. It compares the final policies with the earlier 5×5-trained policies on the same fresh 6×6 test seeds.

```sh
python -m fly_doorkey.direct_study train --jobs 8
python -m fly_doorkey.direct_study evaluate --jobs 8
python -m fly_doorkey.direct_report --output study/direct-6x6/rebuilt-results
```

The evaluation phase uses the original 5×5 policies under `runs/replication/`. Run the earlier replication first if those policies are missing. This study saves its raw logs, policies, and evaluation traces under `runs/direct-6x6/`.

## Test a second MaleCNS subgraph

The [second-subgraph protocol](study/second-subgraph/protocol.md) repeats the direct 6×6 study at 256 units with a mushroom-body-associated mask and its own rewires. Its held-out evaluation also runs the saved 256-unit central-complex and GRU reference policies on the same fresh seeds.

```sh
python -m fly_doorkey.subgraph_study train --jobs 8
python -m fly_doorkey.subgraph_study evaluate --jobs 8
python -m fly_doorkey.subgraph_report --output study/second-subgraph/rebuilt-results
```

To rebuild the included mushroom-body manifest from the same local data files, run:

```sh
python -m fly_doorkey.graph --size 256 --sorted-prefix --weights data/weights-prefix.feather \
  --neuron-class Kenyon_Cell --neuron-class MBON --neuron-class DAN --output data/mb-rebuilt.json
cmp data/mb-rebuilt.json graphs/malecns-mb256.json
```

The runner saves the new training and evaluation logs under `runs/second-subgraph/`. See the [second-subgraph results](study/second-subgraph/results/README.md).

## Cross rewires with training seeds

[Crossed-rewire results and report-ready methods](study/crossed-rewires/results/README.md)

The [crossed-rewire protocol](study/crossed-rewires/protocol.md) trains each of three fixed rewires per graph family under all five training seeds. It reuses compatible archived runs, trains the missing combinations, and retests all final policies on the same fresh 6×6 layouts.

```sh
python -m fly_doorkey.crossed_study train --jobs 8
python -m fly_doorkey.crossed_study evaluate --jobs 8
python -m fly_doorkey.crossed_report --output study/crossed-rewires/rebuilt-results
```

The runner uses the earlier graphs and frozen policies in `runs/direct-6x6/` and `runs/second-subgraph/` and writes the new runs under `runs/crossed-rewires/`.

## Sweep larger DoorKey grids

[Grid-size results and failure diagnostics](study/grid-scaling/results/README.md)

The [grid-size protocol](study/grid-scaling/protocol.md) compares direct training on 7×7, 10×10, and 20×20 with the existing 6×6 reference. It keeps the policy widths, PPO settings, training budget, local observations, and episode cap fixed. A full-grid planner checks every evaluation layout against the episode cap.

```sh
python -m fly_doorkey.grid_scaling train --jobs 8
python -m fly_doorkey.grid_scaling evaluate --jobs 8
python -m fly_doorkey.grid_scaling_report --output study/grid-scaling/rebuilt-results
```

The runner uses the 256-unit reference policies and control graphs in `runs/direct-6x6/`. It saves new runs and raw evaluation traces under `runs/grid-scaling/`.

## Test transfer to an adjacent grid size

[Adjacent-grid transfer and 9×9 results](study/adjacent-grid/results/README.md)

The [adjacent-grid protocol](study/adjacent-grid/protocol.md) compares frozen 6×6 and 7×7 policies with direct training on the next larger grid. The runner completes the five-seed design, chooses the recorded extension from 8×8 validation, and evaluates every frozen policy on a fresh matched test set.

```sh
python -m fly_doorkey.adjacent_study train --jobs 8
python -m fly_doorkey.adjacent_study evaluate --jobs 8
python -m fly_doorkey.adjacent_report --output study/adjacent-grid/rebuilt-results
```

It uses archived runs from `runs/direct-6x6/` and `runs/grid-scaling/` and saves new runs under `runs/adjacent-grid/`.

## Rebuild the graph

The included manifest records original body IDs, edge indices and synapse counts, the rewire seed, and connectivity statistics. Every edge is listed from presynaptic source to postsynaptic target. The extraction uses traced neurons labeled `CX`. It starts with the strongest reciprocal pair and adds the most strongly connected candidate with both an incoming and an outgoing link to the current subset. This keeps the selected graph strongly connected. Self-loops are excluded. A directed edge-swap control preserves in-degree and out-degree for every neuron.

```sh
mkdir -p data
bucket=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
curl -fLsS "$bucket/body-annotations-male-cns-v1.0-minconf-0.5.feather" -o data/annotations.feather
curl -fLsS -r 0-61573503 "$bucket/connectome-weights-male-cns-v1.0-minconf-0.5.feather" -o data/weights-prefix.feather
python -m fly_doorkey.graph --weights data/weights-prefix.feather --sorted-prefix --output data/rebuilt.json
cmp data/rebuilt.json graphs/malecns-cx128.json
```

The byte range ends at the first Arrow batch containing a weight below five synapses in the release's descending weight stream. The extractor checks the ordering through that batch. To scan the entire Feather table, download it as `data/weights.feather` and omit `--sorted-prefix`.

MaleCNS v1.0 data are attributed to Berg et al., FlyEM at HHMI Janelia Research Campus, University of Cambridge, MRC Laboratory of Molecular Biology, and Google Research. The data are distributed under CC BY 4.0. [Dataset](https://male-cns.janelia.org/download/) · [Paper](https://doi.org/10.1016/j.cell.2026.08.015)
