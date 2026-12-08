"""Binary Bayesian network with factor elimination and enumeration."""
from dataclasses import dataclass
from itertools import product
from math import prod


# Each CPT lists P(variable=1 | parents), in binary tuple order.
CPTS = {
    "RoomType": ((), (0.40,)),
    "BossAmbush": (("RoomType",), (0.12, 0.55)),
    "CursedChest": (("RoomType",), (0.08, 0.45)),
    "Footsteps": (("BossAmbush",), (0.15, 0.85)),
    "TorchFlicker": (("BossAmbush", "CursedChest"), (0.10, 0.60, 0.65, 0.90)),
    "RuneGlow": (("CursedChest",), (0.08, 0.88)),
}


def assignments(names):
    for bits in product((0, 1), repeat=len(names)):
        yield dict(zip(names, bits))


def probability(name, row):
    parents, table = CPTS[name]
    index = sum(row[p] << (len(parents)-i-1) for i, p in enumerate(parents))
    chance = table[index]
    return chance if row[name] else 1-chance


@dataclass
class Factor:
    scope: tuple
    table: dict

    def value(self, row):
        return self.table[tuple(row[n] for n in self.scope)]


def build_factor(scope, calculate):
    return Factor(scope, {tuple(row.values()): calculate(row)
                          for row in assignments(scope)})


def multiply(factors):
    scope = tuple(dict.fromkeys(n for f in factors for n in f.scope))
    return build_factor(scope, lambda row: prod(f.value(row) for f in factors))


def normalize(table):
    total = sum(table.values())
    return {k: v/total for k, v in table.items()}


def eliminate(query, evidence):
    factors = []
    for name, (parents, _) in CPTS.items():
        scope = tuple(n for n in (*parents, name) if n not in evidence)
        factors.append(build_factor(scope, lambda row: probability(name, row | evidence)))
    for name in CPTS:
        if name in query or name in evidence:
            continue
        bucket = [f for f in factors if name in f.scope]
        factors = [f for f in factors if name not in f.scope]
        joint = multiply(bucket)
        scope = tuple(n for n in joint.scope if n != name)
        factors.append(build_factor(scope, lambda row: sum(
            joint.value(row | {name: bit}) for bit in (0, 1))))
    joint = multiply(factors)
    return normalize(build_factor(query, lambda row: joint.value(row | evidence)
                                  if all(row.get(n, v) == v for n, v in evidence.items())
                                  else 0.0).table)


def enumerate_joint(query, evidence):
    table = {tuple(row.values()): 0.0 for row in assignments(query)}
    for row in assignments(tuple(CPTS)):
        if all(row[n] == v for n, v in evidence.items()):
            key = tuple(row[n] for n in query)
            table[key] += prod(probability(n, row) for n in CPTS)
    return normalize(table)
