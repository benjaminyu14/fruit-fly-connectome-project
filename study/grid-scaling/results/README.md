# DoorKey performance on larger grids

**The 7×7 grid separated the agents, and 10×10 was the first tested size where all three had zero held-out success.** At 20×20 none of the final policies picked up the key in the held-out episodes. This identifies a difficulty range for the tested policies and training budget. [Protocol](../protocol.md) · [Held-out milestone figure](held-out-milestones.png) · [Learning curves](learning-curves.png)

## Experiment

We trained the 256-unit central-complex mask, its degree-preserving rewires, and the 256-unit GRU directly on each larger grid. Each architecture used training seeds 1101, 2202, and 3303. The same rewire was paired with each seed at every size. Nine compatible 6×6 policies from the earlier study were frozen and reevaluated as a reference.

Every new run used 131,072 environment steps, a 360-step episode cap, the same recurrent PPO settings and bonuses, and the standard local observations and actions. A separate full-grid planner verified all 176 evaluation layouts, including the validation and test layouts. Its longest solution was 68 steps on 20×20. The agents learned using their local observations. [Saved PPO settings](ppo-settings.json) · [Layout certificates](oracle.csv) · [Final policy hashes](held-out-policies.json)

## Final held-out success

| Training and test size | Fly mask | Degree-preserving rewire | GRU |
| --- | ---: | ---: | ---: |
| 6×6 | 94/96 (97.9%) | 92/96 (95.8%) | 95/96 (99.0%) |
| 7×7 | 32/96 (33.3%) | 63/96 (65.6%) | 57/96 (59.4%) |
| 10×10 | 0/96 (0.0%) | 0/96 (0.0%) | 0/96 (0.0%) |
| 20×20 | 0/96 (0.0%) | 0/96 (0.0%) | 0/96 (0.0%) |

Each entry pools three final policies on the same 32 fresh seeds at that size. Greedy evaluation used the original task reward. All 27 new runs and nine reference policies are included. [Per-policy counts](held-out.csv) · [Episode outcomes](held-out-episodes.csv)

At 7×7, the differences depended on which training run succeeded. In seed order, the fly mask solved **32, 0, and 0** test games. Rewires solved **31, 31, and 1**. GRUs solved **28, 0, and 29**. The 7×7 learning scores averaged 6.7%, 14.2%, and 12.9%, respectively, across five checkpoints including step zero. Greedy validation success stayed at zero at every measured checkpoint at both larger sizes. [Per-run scores](per-run.csv) · [Validation counts](validation.csv)

## Where performance broke down

- At **10×10**, the fly mask picked up the key in 2 of 96 held-out episodes, the rewire in 1, and the GRU in 0. No policy opened a door.
- At **20×20**, no final policy picked up the key in any held-out episode.
- An exploratory check of the stochastic training logs shows that the 10×10 runs sometimes completed games while sampling actions. The fly mask reached the goal in 90 completed training episodes, the rewire in 20, and the GRU in 88. At 20×20, the GRU reached the goal once and the other agents reached it zero times. These counts come from policies changing during training. The held-out results measure the final policies with greedy actions.

The results locate the observed failure between the tested 7×7 and 10×10 grids under the fixed budget. Three seeds and one central-complex subgraph limit conclusions about architecture rankings. The matched rewire identity changes with training seed, as in the earlier direct-training study. Layout size also changes how much novelty reward is available. The zero goal counts establish a shared floor in the final evaluation. The ranking at those sizes remains unresolved.
