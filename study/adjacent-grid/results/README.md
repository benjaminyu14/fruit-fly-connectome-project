# Adjacent-grid transfer on DoorKey

On the same fresh **8×8** games, the policies trained on **7×7** scored higher on average than policies trained directly on 8×8 for all three architectures. The largest gap was for the degree-preserving rewire, at **56.6% versus 5.9%**. Direct **9×9** training exposed a different pattern. The central-complex fly mask reached **14.4%**, versus **0.6%** for its rewires and **0%** for the GRU. [Protocol](../protocol.md) · [Transfer figure](transfer-comparison.png) · [Direct training figure](extension.png)

## Methods

Each condition used five training seeds, 256 recurrent units, a 131,072-step training budget, and a 360-step episode cap. We reused the exact degree-preserving rewire assigned to each seed across sizes. The PPO settings, partial observations, action set, and novelty, key and door training bonuses matched the earlier sweep. We reused 15 archived 6×6 policies and nine archived 7×7 policies, verified their saved hashes, and trained 36 new policies across 7×7, 8×8, and 9×9.

We evaluated each frozen policy greedily with the original DoorKey reward. For each target size, both the transferred and directly trained policies played the same 64 fresh layouts (seeds 10000000–10000063). The planner replayed valid solutions on all 304 validation and test layouts, and every solution fit the episode cap. Each result below pools 320 games from five policies. [PPO settings](ppo-settings.json) · [Policy hashes](held-out-policies.json) · [Layout certificates](oracle.csv)

## Held-out goal success

| Training → test size | Fly mask | Degree-preserving rewire | GRU |
| --- | ---: | ---: | ---: |
| 6×6 → 6×6 | 315/320 (98.4%) | 307/320 (95.9%) | 309/320 (96.6%) |
| 6×6 → 7×7 | 199/320 (62.2%) | 180/320 (56.3%) | 145/320 (45.3%) |
| 7×7 → 7×7 | 187/320 (58.4%) | 245/320 (76.6%) | 140/320 (43.8%) |
| 7×7 → 8×8 | 125/320 (39.1%) | 181/320 (56.6%) | 121/320 (37.8%) |
| 8×8 → 8×8 | 62/320 (19.4%) | 19/320 (5.9%) | 98/320 (30.6%) |
| 9×9 → 9×9 | 46/320 (14.4%) | 2/320 (0.6%) | 0/320 (0.0%) |

On 7×7, the fly and GRU transfer scores were close to the direct-training scores. The rewire gained 20.3 percentage points from direct practice. On 8×8, transfer scores exceeded direct-training scores by 19.7 points for the fly mask, 50.6 for rewire, and 7.2 for GRU. The transferred policies beat their matched directly trained policies on three of five seeds for the fly mask (one tie), four of five for rewire, and three of five for GRU. Every architecture's transfer score was below its source-grid score. [Seed-paired differences](paired-transfer.csv) · [Key, door, and goal counts](held-out.csv)

The secondary strong-source analysis selected 7×7 policies that solved at least 15 of 16 final validation games. On 8×8, three such fly policies solved 125/192 games, four such rewires solved 178/256, and one such GRU solved 42/64. The groups have different numbers of policies, so the five-seed comparison remains the main result. [Strong-source breakdown](strong-source-transfer.csv)

## Why the sweep extended to 9×9

The protocol added 9×9 if any architecture reached 8/80 final validation successes on 8×8. The fly mask scored 15/80, the rewire 3/80, and the GRU 24/80, triggering the planned branch. At 9×9, the fly-mask policies solved **0, 3, 21, 0, and 22** of 64 held-out games in training-seed order. The rewire solved **2, 0, 0, 0, and 0**, and the GRU solved zero on every seed. The mask's advantage at this size varied substantially across runs. [Recorded validation decision](extension.json) · [Per-policy outcomes](held-out.csv)

Across the difficulty sweep and this follow-up, 7×7 through 9×9 exposed differences that were hard to see near the 6×6 ceiling. The earlier 10×10 run had zero greedy success for every architecture under the same budget and used three training seeds per architecture. The pattern is specific to the tested subgraph, rewires, and seeds. The 7×7 → 8×8 results show that training on an easier grid can yield a stronger frozen policy on the larger grid under this budget. They leave open whether further training on the larger grid would improve that policy.

The runner checked each training and evaluation configuration against the protocol, verified graph and policy hashes, and checked summary counts against raw episode data. All 90 policy evaluations and 5,760 held-out episodes are included. Raw traces, models, and process logs are under local `runs/adjacent-grid/`. [Episode data](held-out-episodes.csv) · [Training validation counts](validation.csv)
