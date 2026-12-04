# Crossed-rewire results on 6×6 DoorKey

The fly masks had slightly lower average learning scores than their respective rewires at 256 units. The original fly wiring averaged **2.6 percentage points below** the controls in the central-complex family and **3.1 points below** in the mushroom-body family. Differences varied across training seeds. The final fly policies had slightly higher held-out success in both families. [Training matrix](crossed-validation.png) · [Paired gaps](paired-gaps.png) · [Protocol](../protocol.md)

## Report-ready methods

For each of two 256-neuron MaleCNS subgraphs, we trained three fixed directed rewires under each of five training seeds. Each rewire preserved every neuron's incoming and outgoing degree, as well as its family's recurrent edge count and trainable parameter count. We compared each biological mask run with the average of the three rewire runs using the same training seed. All policies trained on 6×6 DoorKey for 131,072 environment steps using the same recurrent PPO settings and exploration, key, and door bonuses. We evaluated the current policy before training and every 16,384 steps on the same 32 validation seeds. The primary learning score was the mean success rate over those nine evaluations. After training, we evaluated every frozen final policy on the same 64 fresh 6×6 seeds. All evaluations used greedy actions and the original environment reward.

The study reused 10 biological-mask runs and six matching rewire runs. It trained the other 24 combinations. The three rewire identities per circuit were fixed by using the first three previously scheduled swap seeds (701–703). The two remaining swap seeds from the prior study are still reported there. The analysis verified graph hashes, archived checkpoint hashes, saved PPO settings, and evaluation seeds. [PPO settings](ppo-settings.json) · [Graph hashes](graphs.json) · [Frozen checkpoints](held-out-policies.json)

## Learning scores

| Circuit | Biological mask | Mean of three rewires | Mask minus rewire | Sample SD of paired gap | Seeds favoring mask |
| --- | ---: | ---: | ---: | ---: | ---: |
| Central complex | 37.7% | 40.3% | −2.6 pp | 11.7 pp | 1 of 5, one tie |
| Mushroom body | 35.5% | 38.6% | −3.1 pp | 14.1 pp | 3 of 5 |

The mushroom-body mask led in three seeds by +13.7, +1.2, and +0.8 points. It trailed by 24.9 points on seed 2202 and 6.1 points on seed 5505, yielding a negative mean gap. The central-complex mask and its rewire average tied exactly at seed 3303. Across the three fixed rewires, averaging each rewire over its five training seeds gave a range of 37.5–45.8% for the central complex and 36.7–40.0% for the mushroom body. Averaging the three rewires within each training seed gave wider ranges of 33.0–48.3% and 33.9–42.9%, respectively. These ranges describe the sampled conditions. [Seed-paired scores](paired.csv) · [Scores by graph](by-graph.csv)

Thirty-eight of 40 runs reached 90% validation success at a recorded checkpoint. Central-complex rewire 702 on training seed 3303 finished at 24/32 on validation and 55/64 on held-out games. Mushroom-body mask seed 2202 finished at 27/32 on validation and 60/64 on held-out games. Both runs are included. [All runs and thresholds](per-run.csv) · [Validation counts](validation.csv)

## Final held-out success

| Circuit | Biological mask | Rewires |
| --- | ---: | ---: |
| Central complex | 318/320 (99.4%) | 922/960 (96.0%) |
| Mushroom body | 313/320 (97.8%) | 934/960 (97.3%) |

Each policy evaluated the same 64 seeds. Each row pools five biological-mask and 15 rewire policies. These descriptive results address the two selected biological graphs and three rewires for each graph. Training seeds and graph identities were reused across cells, so the 15 rewire scores per family share those factors. The primary paired analysis gives each of the five training seeds equal weight. [Held-out counts](held-out.csv) · [All held-out outcomes](held-out-episodes.csv)
