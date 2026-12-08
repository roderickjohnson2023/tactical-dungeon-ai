"""Finite dungeon model and exact dynamic programming."""
from dataclasses import dataclass, replace
from itertools import product
from random import Random


@dataclass(frozen=True)
class State:
    floor: int
    health: int
    stamina: int
    potion: int
    relic: int
    threat: int
    mana: int


START = State(1, 1, 1, 1, 0, 0, 1)
TERMINALS = ("extracted", "defeated")


class DungeonMDP:
    def __init__(self, danger_scale=1.0):
        self.states = tuple(State(*v) for v in product((1, 2), *[(0, 1)] * 6))
        self.transitions = {
            (s, a): self.outcomes(s, a, danger_scale)
            for s in self.states for a in self.actions(s)
        }

    @staticmethod
    def actions(s):
        actions = ["advance", "retreat"]
        if not s.stamina:
            actions.append("rest")
        if s.potion and not s.health:
            actions.append("drink")
        return actions

    @staticmethod
    def outcomes(s, action, scale):
        if action == "retreat":
            return [(1.0, "extracted", 15 * s.relic - 3)]
        if action == "rest":
            return [(1.0, replace(s, stamina=1), -1.3)]
        if action == "drink":
            return [(1.0, replace(s, health=1, potion=0), -1.0)]
        danger = min(0.95, scale * (
            0.08 + 0.24 * s.threat + 0.12 * (1 - s.stamina)
            + 0.08 * (s.floor - 1) - 0.03 * s.mana
        ))
        if s.floor == 2 and s.relic:
            success, reward = "extracted", 22
        else:
            success = replace(s, floor=2, stamina=0, threat=1-s.threat,
                              relic=int(s.relic or s.floor == 2))
            reward = 4.0 if s.floor == 2 else -0.5
        injury = replace(s, health=0, stamina=0) if s.health else "defeated"
        return [(1-danger, success, reward),
                (danger, injury, -3.0 if s.health else -24.0)]

    def sample(self, state, action, rng: Random):
        draw = rng.random()
        outcomes = self.transitions[state, action]
        for probability, nxt, reward in outcomes:
            draw -= probability
            if draw < 0:
                return nxt, reward
        return outcomes[-1][1:]


def action_value(model, state, action, values, gamma):
    return sum(p * (r + gamma * values.get(nxt, 0.0))
               for p, nxt, r in model.transitions[state, action])


def greedy(model, state, values, gamma):
    actions = model.actions(state)
    return max(actions, key=lambda a: action_value(model, state, a, values, gamma))


def evaluate(model, policy, gamma, tol=1e-11):
    values = dict.fromkeys(model.states, 0.0)
    while True:
        updated = {s: action_value(model, s, policy[s], values, gamma)
                   for s in model.states}
        if max(abs(updated[s]-values[s]) for s in values) < tol:
            return updated
        values = updated


def value_iteration(model, gamma=0.94, tol=1e-10):
    values = dict.fromkeys(model.states, 0.0)
    sweeps = 0
    while True:
        updated = {s: max(action_value(model, s, a, values, gamma)
                          for a in model.actions(s)) for s in model.states}
        sweeps += 1
        if max(abs(updated[s]-values[s]) for s in values) < tol:
            return updated, {s: greedy(model, s, updated, gamma) for s in values}, sweeps
        values = updated


def policy_iteration(model, gamma=0.94):
    policy = dict.fromkeys(model.states, "retreat")
    improvements = 0
    while True:
        values = evaluate(model, policy, gamma)
        improved = {s: greedy(model, s, values, gamma) for s in policy}
        improvements += 1
        if policy == improved:
            return values, improved, improvements
        policy = improved
