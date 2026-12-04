# Direct training on 6×6 DoorKey

Training directly on 6×6 improved final 6×6 success for all three 128-unit architectures compared with transfer from 5×5. Increasing the width to 256 helped the fly mask, which then beat the GRU in all five seed-matched comparisons on the learning metric. The degree-preserving rewire had the highest average learning score at both widths. [Protocol](../protocol.md) · [Learning curves](learning-curves.png) · [Held-out comparison](held-out-6x6.png)

## Learning speed on 6×6

The primary score is the mean success rate over nine scheduled evaluations from 0 to 131,072 training steps. Each evaluation uses the same 32 validation seeds, greedy action selection, and the original DoorKey reward. Values are means and sample standard deviations across five runs.

| Architecture | 128 units | 256 units | Change |
| --- | ---: | ---: | ---: |
| MaleCNS mask | 28.1% ± 19.7 pp | 37.7% ± 10.8 pp | +9.6 pp |
| Degree-preserving rewire | 41.7% ± 12.4 pp | 41.1% ± 14.2 pp | −0.6 pp |
| GRU | 30.9% ± 8.6 pp | 23.1% ± 6.2 pp | −7.8 pp |

At 128 units, the fly mask trailed the rewire by 13.5 points on average. At 256 units, the gap narrowed to 3.4 points. The fly mask scored higher than the rewire on two of five training seeds at each width. At 256 units it outscored the GRU on all five seeds, by 14.7 points on average. The results are descriptive and apply to this subgraph and training setup. [Paired differences](paired.csv)

Twenty-nine of the 30 runs reached at least 90% validation success at one or more checkpoints. The exception was the 128-unit fly mask on seed 3303. It solved one of 32 validation games at the final checkpoint and four of 64 held-out games. The other four 128-unit fly policies solved 62–64 of 64 held-out games each. This run is included in all averages. [All runs and thresholds](per-run.csv) · [Checkpoint counts](validation.csv)

## Final 6×6 success

Every final policy was evaluated on the same 64 fresh 6×6 seeds. Each table entry pools five policies, for 320 episodes per condition.

| Architecture | Trained on 5×5, 128 units | Trained on 6×6, 128 units | Trained on 6×6, 256 units |
| --- | ---: | ---: | ---: |
| MaleCNS mask | 157/320 (49.1%) | 258/320 (80.6%) | 318/320 (99.4%) |
| Degree-preserving rewire | 175/320 (54.7%) | 319/320 (99.7%) | 313/320 (97.8%) |
| GRU | 110/320 (34.4%) | 319/320 (99.7%) | 317/320 (99.1%) |

The 5×5-trained policies often reached intermediate milestones on 6×6. For example, the fly policies picked up the key in 273 of 320 episodes, opened the door in 239, and reached the goal in 157. For the slow seed 3303 among the directly trained 128-unit fly policies, key pickup occurred in just four of 64 episodes, and all four ended in success. [Per-policy and milestone counts](held-out.csv) · [Per-episode outcomes](held-out-episodes.csv)

## Scope and reproducibility

All 30 training runs and 45 held-out policy evaluations are included. All runs used the same step budget and training bonuses. The 128- and 256-unit fly masks are nested selections from one MaleCNS circuit, with 6,716 and 20,609 directed edges respectively. Changing width also changes the wiring available to the masked core. The masked agents had 110,144 and 170,954 trainable parameters at widths 128 and 256. The corresponding GRUs had 229,064 and 591,048.

The code checked the seed ranges, training configurations, counts against raw traces, and hashes of the frozen policies. It also verified that the 5×5 transfer checkpoints match the original replication. Full action traces, configs, training logs, rewired graphs, and checkpoints are under local `runs/direct-6x6/`. [Machine-readable summary](summary.json) · [Frozen policy hashes](held-out-policies.json)
