import unittest
from dataclasses import replace
from itertools import product

from bayesian_network import eliminate, enumerate_joint
from mdp import START, TERMINALS, DungeonMDP, action_value, policy_iteration, value_iteration
from q_learning import train
from vpi import HIDDEN, SCAN_COST, choose_action, scouting


class PartnerBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DungeonMDP()
        cls.values, cls.policy, _ = value_iteration(cls.model)

    def test_transition_distribution(self):
        self.assertEqual(len(self.model.states) + len(TERMINALS), 130)
        valid = set(self.model.states) | set(TERMINALS)
        for outcomes in self.model.transitions.values():
            self.assertAlmostEqual(sum(p for p, _, _ in outcomes), 1.0)
            self.assertTrue(all(0 <= p <= 1 and n in valid for p, n, _ in outcomes))

    def test_planner_agreement_and_residual(self):
        values, policy, _ = policy_iteration(self.model)
        self.assertEqual(policy, self.policy)
        for s in policy:
            self.assertAlmostEqual(values[s], self.values[s], places=7)
            self.assertAlmostEqual(self.values[s], action_value(
                self.model, s, policy[s], self.values, .94), places=8)

    def test_elimination_matches_enumeration(self):
        names = ("Footsteps", "TorchFlicker", "RuneGlow")
        for bits in product((0, 1), repeat=3):
            evidence = dict(zip(names, bits))
            actual = eliminate(HIDDEN, evidence)
            expected = enumerate_joint(HIDDEN, evidence)
            for key in expected:
                self.assertAlmostEqual(actual[key], expected[key], places=12)

    def test_scan_consumes_mana_once(self):
        scenes = [dict(zip(("Footsteps", "TorchFlicker", "RuneGlow"), bits))
                  for bits in product((0, 1), repeat=3)]
        evidence = next(e for e in scenes if scouting(self.model, self.values, START, e)["scan"])
        action, state, charge = choose_action(self.model, self.values, START, evidence, lambda: (0, 0))
        self.assertIn(action, self.model.actions(state))
        self.assertEqual(state, replace(START, mana=0))
        self.assertEqual(charge, -SCAN_COST)
        self.assertFalse(scouting(self.model, self.values, state, evidence)["scan"])

    def test_q_learning_is_reproducible(self):
        for strategy in ("epsilon_decay", "optimistic"):
            args = (self.model.states, self.model.actions, self.model.sample, 2, strategy, 150)
            policy, returns = train(*args)
            self.assertEqual(train(*args), (policy, returns))
            self.assertEqual(len(returns), 150)
            self.assertTrue(all(a in self.model.actions(s) for s, a in policy.items()))


if __name__ == "__main__":
    unittest.main()
