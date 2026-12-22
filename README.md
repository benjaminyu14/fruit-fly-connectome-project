# Fruit fly wiring for MiniGrid DoorKey

We tested whether wiring an agent’s memory using connections from a fruit fly’s nervous system helps it learn DoorKey. The agent sees only nearby tiles and has to find a key, open a locked door, and reach the goal. We trained three types of agents with recurrent PPO: one with fly wiring, one with shuffled wiring that keeps each neuron’s incoming and outgoing connection counts, and a GRU baseline.

The fly-wired agents learned the task. Which model did best depended on the grid size and training seed. All three had zero success on held-out 10×10 and 20×20 layouts under the tested training budget.

[Watch the pilot rollout](checkpoint/fly-rollout.gif)

## Run an example

Use Python 3.11. This trains a fly-wired agent on 5×5 DoorKey and saves the policy, validation results, and a rollout GIF under `runs/fly-demo/`.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m fly_doorkey.experiment train --agent fly --graph graphs/malecns-cx128.json \
  --steps 131072 --eval-every 16384 --novelty 0.02 --key-bonus 0.10 --door-bonus 0.20 \
  --output runs/fly-demo
```

The bonuses are for exploring new cells, picking up the key, and opening the door. Evaluation uses the original DoorKey reward.

## Experiments

| Experiment | Details |
| --- | --- |
| Five-seed 5×5 runs and reward ablation | [Protocol](study/protocol.md) · [Results](study/results/README.md) |
| Direct training and transfer on 6×6 | [Protocol](study/direct-6x6/protocol.md) · [Results](study/direct-6x6/results/README.md) |
| A second fly subgraph from the mushroom body | [Protocol](study/second-subgraph/protocol.md) · [Results](study/second-subgraph/results/README.md) |
| Multiple shuffled graphs per training seed | [Protocol](study/crossed-rewires/protocol.md) · [Results](study/crossed-rewires/results/README.md) |
| Training on 7×7, 10×10, and 20×20 | [Protocol](study/grid-scaling/protocol.md) · [Results](study/grid-scaling/results/README.md) |
| Adjacent-grid transfer and direct training through 9×9 | [Protocol](study/adjacent-grid/protocol.md) · [Results](study/adjacent-grid/results/README.md) |

## Rebuild the graph

The [graph manifests](graphs/) are included. The extractor keeps directed connections with at least five synapses. To rebuild the 128-neuron central-complex graph from MaleCNS v1.0:

```sh
mkdir -p data
bucket=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
curl -fLsS "$bucket/body-annotations-male-cns-v1.0-minconf-0.5.feather" -o data/annotations.feather
curl -fLsS -r 0-61573503 "$bucket/connectome-weights-male-cns-v1.0-minconf-0.5.feather" -o data/weights-prefix.feather
python -m fly_doorkey.graph --weights data/weights-prefix.feather --sorted-prefix --output data/rebuilt.json
cmp data/rebuilt.json graphs/malecns-cx128.json
```

MaleCNS v1.0 is from Berg et al. and is available under CC BY 4.0. [Dataset](https://male-cns.janelia.org/download/) · [Paper](https://doi.org/10.1016/j.cell.2026.08.015)
