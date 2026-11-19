# DoorKey replication protocol

This protocol was set before running the replication. The initial pilot used seed 0 and informed the settings below. It is excluded from the replication summaries.

## Training runs

- Run recurrent PPO on DoorKey-5x5 with the pilot architecture, optimizer settings, and 128-unit recurrent width. Use 131,072 environment steps per run. Evaluate before training and every 16,384 steps.
- Run the MaleCNS mask, a degree-preserving rewire, and the GRU with training seeds 1101, 2202, 3303, 4404, and 5505. Each seed supplies the same eight initial vector-environment seeds across architectures. The five groups of initial environment seeds are disjoint.
- Keep the pilot MaleCNS mask fixed. Generate five rewires directly from the original mask with swap seeds 701, 702, 703, 704, and 705 in training-seed order. Use the existing directed swap routine and verify degree preservation. Rewire runs vary both the training seed and the graph. This design estimates performance over randomized wiring without isolating those two contributions to variance.
- Train all three architectures with 0.02 for entering a new cell in an episode, 0.10 for first key pickup, and 0.20 for first door opening. Compare the GRU runs with five additional GRU runs that use the same training seeds, budget, and 0.02 novelty bonus alone. This ablation measures the combined contribution of the key and door bonuses on the GRU.

## Evaluation and summaries

- Greedy validation uses the original DoorKey reward and layout seeds 1000000 through 1000031 at every checkpoint. Report every seed. The primary score is the equally weighted mean of the nine validation success fractions, including the pretraining checkpoint. Summarize the mean and between-run sample standard deviation per architecture and show each paired difference relative to the fly mask. Report the first recorded checkpoint at or above 90% success, with non-reaching runs identified explicitly. For the reward ablation, use the same primary score and report each paired GRU difference.
- Use the final 131,072-step checkpoint for every held-out evaluation. Evaluate the 15 main policies greedily on 64 new DoorKey-5x5 seeds beginning at 2000000 and 64 DoorKey-6x6 seeds beginning at 3000000. Use original task rewards in both. Report transfer to 6x6 separately. Seed ranges define separate draws from each environment generator, and layouts can repeat by chance. Keep all policies and settings fixed when opening these results.
- Keep raw per-seed validation and held-out counts and all run logs. A low score is a result. If a process fails to produce results, retain its logs and retry the same configuration for infrastructure errors. Disclose missing runs or protocol deviations.
