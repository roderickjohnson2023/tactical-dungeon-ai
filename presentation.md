# Tactical Dungeon and Relic Extraction AI
## Partner B · Slides 7–11 and demo notes

| Slide | Title | Put on the slide | Visual |
|---:|---|---|---|
| 7 | When should the party retreat? | 130 states. At γ = .94, value and policy iteration agreed on all 128 decisions. For a relic carrier at low HP with no potion or mana and high threat, exhaustion shifted the retreat threshold from .550× to .450× danger. | `results/mdp_sensitivity.png` |
| 8 | Epsilon decay learned a stronger policy | Five seeds × 16,000 episodes per strategy. Agreement 75.3% vs 54.8%. Mean value gap 0.564 vs 2.317. | `results/learning_curves.png` |
| 9 | Room clues update hidden-risk estimates | Room type → ambush and curse. Ambush → footsteps. Curse → rune glow. Both → torch flicker. Three queries matched enumeration within 2.22 × 10⁻¹⁶. | `results/bayesian_network.png` |
| 10 | Two start clue patterns justified a scan | Perfect reveal costs 0.75 reward units and one mana. Patterns 101 and 111 have net gains +0.136 and +0.191. Bit order is footsteps, flicker, glow. | `results/scouting.png` |
| 11 | Scanning did not improve average run return | At 1.00× danger, mean returns were 12.235, 13.404, and 12.845 for MDP, evidence-only, and evidence-plus-scan. Relic extraction counts were 444, 342, and 339 out of 500. | `results/simulation.png` |

## Speaker notes

**7** Explain the health and stamina buckets. Then change gamma in the explorer. Contrast the action threshold for the same relic carrier with full versus depleted stamina.

**8** Cover epsilon-greedy and optimistic initialization. Policy agreement counts matching actions, and the value gap measures the cost of the learned choices under the known model. The two metrics can differ when multiple actions have similar values.

**9** Explain why the two hidden variables can be correlated, even before seeing the three clues. Describe multiplying the factors that contain an eliminated variable and summing over that variable.

**10** Compare the best expected action before revealing the hazards to the expected best action given a reveal. Account for the lower continuation value after consuming mana.

**11** Distinguish extraction with a relic from safe exit without a relic. Explain that the VPI rule uses base-model continuation values. The experiment measures the Partner B simulator. Update this slide with shared-game results when the team's code is merged.

## Backup demo script · about 90 seconds

1. **0:00–0:25** Open the explorer. Point to the 128 matching decisions and the start value. Open the state selector and pick a low-HP carrier to show the retreat action.
2. **0:25–0:45** Return to the initial state. Change the discount to 0.75, solve again, and click the step button to sample a transition. Show the reward and resource update.
3. **0:45–1:10** Show the learning curve. Compare the policy agreement and gap metrics across both sets of seeds.
4. **1:10–1:30** Show the scouting plot and compare the two positive bars to the full-run experiment. Explain what future costs the local scouting decision omits.

## Oral defense practice

- **Why solve the MDP before training Q-learning?** It gives a reference policy and lets us measure how much value the learned policy loses.
- **Why does Q-learning qualify as model-free here?** The learner receives states, legal actions, and sampled steps. It never reads the transition or reward tables. Exact evaluation after training is a separate measurement.
- **What makes a scan worthwhile?** A reveal can change the best action. Its expected benefit must cover both the immediate reward cost and the effect of reduced mana on the following decision.
- **Why can positive local VPI coexist with weak episode results?** The utility of each room is calculated with the base MDP's continuation values. Those values omit effects from evidence-conditioned actions in later rooms.
