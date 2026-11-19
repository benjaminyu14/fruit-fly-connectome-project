# DoorKey replication results

The fly-wired agent had a small average lead on the planned learning metric. The differences varied across seeds. The clearest pattern was that the key and door bonuses accelerated GRU learning in four of five paired runs. All three architectures performed well on fresh 5×5 seeds and transferred poorly to 6×6. [Figure](results.png) · [Protocol](../protocol.md)

## Learning on 5×5

The primary metric averages greedy success fractions over nine checkpoints, including the pretraining checkpoint. Each checkpoint uses the same 32 validation seeds and the original DoorKey reward. Reported standard deviations describe variation across the five training runs per condition.

| Condition | Mean validation success | Between-run SD | Final validation successes |
| --- | ---: | ---: | ---: |
| MaleCNS mask | 56.6% | 5.4 pp | 158/160 |
| Degree-preserving rewire | 54.4% | 5.6 pp | 160/160 |
| GRU with all bonuses | 55.0% | 15.2 pp | 156/160 |
| GRU with novelty only | 42.6% | 7.2 pp | 153/160 |

The fly mask led the rewire by **2.2 percentage points** on average and had a higher score in four of five paired runs. It led the GRU by **1.6 points** on average. The GRU scored higher in four of five pairs, and the average gap came from seed 4404, where the fly score was 24.3 points higher. These runs leave the size and consistency of a fly-wiring advantage uncertain. [Paired differences](paired.csv) · [Checkpoint counts](validation.csv)

Adding the first-key-pickup and first-door-opening bonuses to the GRU increased mean validation success by **12.4 points** versus novelty alone. The combined bonuses improved four of five paired runs. The median first checkpoint at or above 90% was 65,536 steps with the combined bonuses and 81,920 with novelty alone. The comparison estimates the joint contribution of the two milestone bonuses. [Run-level scores and thresholds](per-run.csv)

| Training seed | MaleCNS mask | Rewire | GRU, all bonuses | GRU, novelty only |
| --- | ---: | ---: | ---: | ---: |
| 1101 | 81,920 | 81,920 | 49,152 | 114,688 |
| 2202 | 65,536 | 65,536 | 65,536 | 81,920 |
| 3303 | 49,152 | 65,536 | 49,152 | 81,920 |
| 4404 | 65,536 | 81,920 | 114,688 | 81,920 |
| 5505 | 81,920 | 65,536 | 65,536 | 98,304 |

The table gives the first recorded training step at which at least 29 of 32 validation episodes succeeded. Every run reached that threshold at least once.

## Held-out evaluation

Each final policy ran greedily on the same 64 fresh seeds for each grid size. Reporting uses the final checkpoint for every seed. The 6×6 evaluation measures transfer from 5×5 training. Rates are averaged across the five trained policies per architecture.

| Architecture | 5×5 successes | 5×5 mean | 6×6 successes | 6×6 mean | 6×6 between-run SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| MaleCNS mask | 315/320 | 98.4% | 147/320 | 45.9% | 22.7 pp |
| Degree-preserving rewire | 320/320 | 100% | 140/320 | 43.8% | 23.2 pp |
| GRU | 314/320 | 98.1% | 119/320 | 37.2% | 4.9 pp |

The fly-wired policies ranged from 8 to 47 successes out of 64 on 6×6. All three architectures averaged below 50% on the larger grid. [Held-out counts](held-out.csv) · [Per-episode outcomes](held-out-episodes.csv)

## Reproducibility and limits

All 20 scheduled CPU training runs and 30 held-out evaluations completed and are included. The study kept the pilot’s 128-unit width. The masked policies have 110,144 trainable parameters each and the GRU has 229,064. The result applies to the one MaleCNS subgraph studied. Each rewire run used a different graph and training seed, so its variability includes both. Validation and held-out seeds were disjoint, while different seeds can generate the same small-grid layout. The reward ablation covers only the GRU and keeps novelty in both conditions.

Runs used PyTorch 2.9.1, MiniGrid 3.0.0, Gymnasium 1.2.2, and Stable-Baselines3 and SB3 Contrib 2.7.1. Full logs, per-episode validation traces, configuration files, and model checkpoints are in the local `runs/replication/` directory. The reporting code cross-checks counts against episode traces and verifies the graph degrees, seed ranges, and saved policy hashes. [Machine-readable summary](summary.json) · [Frozen policy hashes](held-out-policies.json)
