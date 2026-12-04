# Second MaleCNS subgraph on 6×6 DoorKey

The mushroom-body mask scored **1.7 percentage points higher on average** than its own degree-preserving rewire across training checkpoints. It scored higher on **two of five paired seeds**. The central-complex mask from the earlier study averaged **3.4 points below** its rewire and likewise led on two of five seeds. The average gaps changed sign across subgraphs, with substantial variation across pairs. [Protocol](../protocol.md) · [Learning curves and paired differences](learning-comparison.png)

## Results

All conditions have 256 recurrent units and five training seeds. The primary learning score averages greedy validation success across nine checkpoints. Held-out success pools the final five policies per condition on the same 64 new 6×6 game seeds, with no reward bonuses.

| Condition | Mean validation success | Between-run SD | Final held-out success |
| --- | ---: | ---: | ---: |
| Mushroom-body mask | 35.5% | 15.2 pp | 314/320 (98.1%) |
| Mushroom-body rewire | 33.8% | 7.5 pp | 319/320 (99.7%) |
| Central-complex mask | 37.7% | 10.8 pp | 317/320 (99.1%) |
| Central-complex rewire | 41.1% | 14.2 pp | 314/320 (98.1%) |
| GRU | 23.1% | 6.2 pp | 317/320 (99.1%) |

The five mushroom-body mask-minus-rewire gaps were **+19.4, −12.2, +12.2, −0.7, and −10.4 points**, with a sample standard deviation of 13.9 points. Four of five mushroom-body mask runs and all five of its rewires reached 90% validation success at some checkpoint. Mask seed 2202 never reached that threshold on validation and still solved 60 of 64 fresh held-out games at the end. Every run is included in the averages. [Per-run scores](per-run.csv) · [Paired differences](paired.csv) · [Held-out counts](held-out.csv)

## Graphs and interpretation

The mushroom-body-associated subgraph contains 169 Kenyon cells, 59 mushroom-body output neurons, and 28 dopaminergic neurons by the MaleCNS annotations. The graph contains 6,183 directed edges and shares no neurons with the central-complex subgraph, which has 20,609 edges. The mushroom-body mask and its rewire each have 142,102 trainable parameters. The central-complex mask and its rewire each have 170,954. The GRU has 591,048. [Mushroom-body graph manifest](../../../graphs/malecns-mb256.json) · [Mushroom-body cell classes](https://elifesciences.org/articles/04577)

The degree-preserving controls match edge count and degree profile within each graph family. Scores across the two biological masks also reflect their different edge counts and degree profiles. The two selected circuits give mixed evidence for a consistent advantage from biological wiring.

All ten new training runs and 25 final evaluations are included. The central-complex and GRU rows reuse the earlier training runs, with their frozen policies retested on the new set of 64 held-out seeds. The runner preserves raw traces, every config, rewired graph, policy checkpoint, and log under local `runs/second-subgraph/`. [Checkpoint counts](validation.csv) · [Episode outcomes](held-out-episodes.csv) · [Frozen policy hashes](held-out-policies.json)
