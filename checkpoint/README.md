# Professor checkpoint · November 18, 2026

**Data collection and training are running end to end.** A random policy reached the goal on 3 of 32 validation layouts. The training pipeline records key pickup, door opening, and goal completion, and saves action traces and trained policies. [Fly-wired agent rollout](fly-rollout.gif)

**All three PPO agents solve the small task in this pilot.** Each reached 32 of 32 greedy validation successes by 131,072 training steps. The fly mask first reached 32 of 32 at the 65,536-step evaluation, the rewire at 81,920, and the GRU at 98,304. These are observed checkpoints from a single training seed, so the differences are preliminary. [Learning curves](learning-curves.png) · [Plot data](validation.csv)

**Exploration and action selection both matter.** After 65,536 steps, the GRU trained with only the task reward solved 12 of 32 validation layouts when sampling actions. The GRU trained with a per-cell novelty reward solved 32 of 32 when sampling. Both scored 0 of 32 when choosing the most probable action at each step. The longer comparison gave all three agents the same bonuses during training: 0.02 per newly visited cell, 0.10 for first key pickup, and 0.20 for first door opening. Every validation run used the original task reward. The environment stayed at DoorKey-5x5 with local observations and the standard action set.

| Agent | Recurrent width | Trainable parameters | At 131,072 steps |
| --- | ---: | ---: | ---: |
| GRU | 128 | 229,064 | 32/32 |
| MaleCNS mask | 128 | 110,144 | 32/32 |
| Directed rewire | 128 | 110,144 | 32/32 |

The MaleCNS mask has 6,716 directed edges. The rewire preserves each neuron's incoming and outgoing degree and shares 3,293 edges with the original mask. Both graphs are strongly connected. The GRU matches recurrent width and has more trainable parameters because of its gates. [Graph and extraction method](../README.md#rebuild-the-graph)

The pilot used CPU, PyTorch 2.9.1, training seed 0, and validation layouts seeded 1000000–1000031. The sampled validation used action seed 0. The longer combined-bonus runs differ in both reward and training budget from the 65,536-step GRU runs. The pilot leaves open which bonuses are needed and whether the learning-speed differences hold across independent training seeds, additional rewires, or new layouts.
