# CIS 475 Option 2 · Partner B
## Tactical Dungeon and Relic Extraction AI

Open **dungeon_explorer.html** in a browser to inspect a state, change the discount, and step through a sample episode. At the default discount the page independently recomputes the Python policy from the exported transition data. The model and plots are already generated.

## Run and reproduce

From this directory with Python 3.10 or newer:

```sh
python -m unittest -v
python -m pip install -r requirements.txt
python experiments.py
```

Matplotlib is only used for plots. The planning, learning, Bayesian inference and scouting code use the standard library. Seeds are fixed in the experiment runner.

| File | Purpose |
|---|---|
| `mdp.py` | State and transition model, value iteration and policy iteration |
| `q_learning.py` | Model-free learner with epsilon decay or optimistic initialization |
| `bayesian_network.py` | Six CPTs, exact variable elimination and enumeration reference |
| `vpi.py` | Scout utility, mana consumption and decision interface |
| `experiments.py` | Generates the CSVs, plots, model export and browser explorer |
| `results/summary.json` | Machine-readable headline results |
| `report.md` | Partner B text for the shared technical report |
| `presentation.md` | Slides 7–11 content, speaker notes, defense questions and demo script |
| `decision_log.md` | Four decisions for the shared project log |

## Integrate into Partner A's dungeon loop

1. Translate the current game state into `mdp.State(floor, health, stamina, potion, relic, threat, mana)`. Floor is 1 or 2. Every other field is a 0/1 bucket, with 1 meaning high or available. Agree on the actual HP and stamina cutoffs when mapping game units to these buckets.
2. Construct `model = DungeonMDP(danger_scale)` and compute `values, policy, _ = value_iteration(model)` once per difficulty. During the demo, use `policy[state]` for planner-only mode, or use the dictionary returned by `train(...)` for learner-only mode.
3. For scouting, call `action, after_scan, charge = choose_action(model, values, state, evidence, reveal)`. Evidence is a dictionary keyed by `Footsteps`, `TorchFlicker`, and `RuneGlow`, with binary values. Provide a callback returning the current room's actual `(BossAmbush, CursedChest)` bits, in that order. The room must already have these hidden values before the player sees any clues. A scan calls the callback once. If triggered, persist `after_scan.mana`, apply `charge` to reward, and retain the revealed facts until leaving the room. Feed those persisted facts back as evidence when making another decision in the same room.
4. Route `advance` to pathfinding and guardian combat, `retreat` to the exit route, `rest` to the stamina update, and `drink` to potion inventory plus HP. Let the actual game update its own state. `model.sample` serves as the stand-in transition function for the packaged simulation. If the shared game adds different rewards or risks, recalibrate the model from those rules before quoting its values for the shared game.

The exported `results/mdp_model.json` uses indexed successors and outcome triples `[probability, next_state_index, reward]`. The browser explorer is bundled with the project. Confirm the instructor's external tool and import format from the assignment before using the JSON there.

## Scope and disclosure

The included simulation integrates the planning model with room evidence and optional scouting. The Partner A grid, search, equipment, and combat code was unavailable in this workspace. The numerical results describe this simulator. The abstract danger model, utility values, scan price, and training settings are design choices documented in the decision log and report.

AI assistance disclosure for the team submission. ChatGPT generated Partner B's draft implementation, tests, experiment scripts, browser explorer and written material. Identify any changes or verification performed by each teammate in the final contribution statements.
