"""Scouting decision and interface for the shared dungeon loop."""
from dataclasses import replace

from bayesian_network import eliminate
from mdp import action_value

SCAN_COST = 0.75
HIDDEN = ("BossAmbush", "CursedChest")
# Payoffs are incremental entry effects in the same units as MDP rewards.
ENTRY_PAYOFF = {(0, 0): 10, (0, 1): -8, (1, 0): -12, (1, 1): -22}


def scouting(model, values, state, evidence, gamma=0.94, spell_cost=SCAN_COST):
    posterior = eliminate(HIDDEN, evidence)
    safe_actions = [a for a in model.actions(state) if a != "advance"]

    def scores(candidate):
        abstain = max(action_value(model, candidate, a, values, gamma)
                      for a in safe_actions)
        advance = action_value(model, candidate, "advance", values, gamma)
        return {key: (advance + payoff, abstain)
                for key, payoff in ENTRY_PAYOFF.items()}

    def expected(table, index):
        return sum(p * table[key][index] for key, p in posterior.items())

    def informed(table):
        return sum(p * max(table[key]) for key, p in posterior.items())

    prior = scores(state)
    baseline = max(expected(prior, 0), expected(prior, 1))
    gross = informed(prior) - baseline
    spent = replace(state, mana=0)
    net = informed(scores(spent)) - spell_cost - baseline if state.mana else None
    return {"posterior": posterior, "gross_vpi": gross, "net_gain": net,
            "scan": net is not None and net > 0}


def choose_action(model, values, state, evidence, reveal=None, gamma=0.94):
    """Return the action, post-scout state, and immediate scouting reward."""
    info = scouting(model, values, state, evidence, gamma)
    posterior = info["posterior"]
    charge = 0.0
    if info["scan"] and reveal is not None:
        hidden = reveal()
        state = replace(state, mana=0)
        posterior = {hidden: 1.0}
        charge = -SCAN_COST
    utility = sum(p * ENTRY_PAYOFF[key] for key, p in posterior.items())
    action = max(model.actions(state), key=lambda a:
                 action_value(model, state, a, values, gamma)
                 + (utility if a == "advance" else 0))
    return action, state, charge
