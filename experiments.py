"""Reproduce the Partner B tables, plots and browser validation inputs."""
import csv
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bayesian_network import assignments, eliminate, enumerate_joint, CPTS
from mdp import DungeonMDP, START, State, TERMINALS, evaluate, policy_iteration, value_iteration
from q_learning import train
from vpi import HIDDEN, choose_action, scouting

ROOT = Path(__file__).parent
OUT = ROOT / "results"
GAMMA = 0.94


def csv_file(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(name, fig):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def mdp_experiments(model, values, policy):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for gamma in (0.75, 0.90, GAMMA, 0.99):
        scores, retreats = [], []
        for scale in (0.65, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5):
            trial = DungeonMDP(scale)
            v, p, _ = value_iteration(trial, gamma)
            scores.append(v[START])
            retreats.append(sum(a == "retreat" for a in p.values()))
            rows.append(dict(gamma=gamma, danger_scale=scale, start_value=v[START],
                             retreat_states=retreats[-1]))
        xs = (0.65, 0.85, 1.0, 1.2, 1.5, 2.0, 2.5)
        axes[0].plot(xs, scores, "o-", label=str(gamma))
        axes[1].plot(xs, retreats, "o-", label=str(gamma))
    for ax, label in zip(axes, ("Start value", "Retreat states out of 128")):
        ax.set(xlabel="Danger multiplier", ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend(title="Discount")
    save_plot("mdp_sensitivity.png", fig)
    csv_file("mdp_sensitivity.csv", rows)
    thresholds = []
    for s in (State(2, h, st, p, 1, 1, 0) for h, st, p in
              [(0, 1, 0), (0, 0, 0), (1, 1, 0), (0, 1, 1)]):
        first = None
        for i in range(1, 161):
            scale = i * .025
            trial = DungeonMDP(scale)
            _, p, _ = value_iteration(trial, GAMMA)
            if p[s] == "retreat":
                first = scale
                break
        thresholds.append(dict(**asdict(s), first_retreat_scale=first))
    csv_file("retreat_thresholds.csv", thresholds)


def learning_experiments(model, values, policy):
    metrics, traces = [], []
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for strategy in ("epsilon_decay", "optimistic"):
        runs = []
        for seed in range(5):
            learned, returns = train(model.states, model.actions, model.sample, seed, strategy)
            actual = evaluate(model, learned, GAMMA)
            metrics.append(dict(strategy=strategy, seed=seed,
                                agreement_pct=100 * mean(learned[s] == policy[s] for s in policy),
                                mean_value_gap=mean(values[s]-actual[s] for s in policy),
                                start_value_gap=values[START]-actual[START],
                                final_500_return=mean(returns[-500:])))
            traces.extend(dict(strategy=strategy, seed=seed, episode=i, discounted_return=r)
                          for i, r in enumerate(returns, 1))
            runs.append([mean(returns[i:i+500]) for i in range(0, len(returns), 500)])
        xs = list(range(500, 16001, 500))
        batches = list(zip(*runs))
        ax.plot(xs, [mean(b) for b in batches], label=strategy)
        ax.fill_between(xs, [min(b) for b in batches], [max(b) for b in batches], alpha=.15)
    ax.set(xlabel="Training episode", ylabel="Mean discounted return (500 episodes)")
    ax.legend()
    ax.grid(alpha=.2)
    save_plot("learning_curves.png", fig)
    csv_file("learning_metrics.csv", metrics)
    csv_file("episode_returns.csv", traces)
    return {strategy: {metric: mean(row[metric] for row in metrics if row["strategy"] == strategy)
                       for metric in ("agreement_pct", "mean_value_gap", "start_value_gap",
                                      "final_500_return")}
            for strategy in ("epsilon_decay", "optimistic")}


def scout_experiments(model, values):
    queries = [(("BossAmbush",), {"Footsteps": 1}),
               (("CursedChest",), {"RuneGlow": 1}),
               (HIDDEN, {"TorchFlicker": 1, "Footsteps": 0})]
    errors = []
    for query, evidence in queries:
        ve, brute = eliminate(query, evidence), enumerate_joint(query, evidence)
        errors.append(dict(query=query, evidence=evidence,
                           elimination={str(k): v for k, v in ve.items()},
                           enumeration={str(k): v for k, v in brute.items()},
                           max_error=max(abs(ve[k]-brute[k]) for k in ve)))
    (OUT / "inference_validation.json").write_text(json.dumps(errors, indent=2))
    rows = []
    for evidence in assignments(("Footsteps", "TorchFlicker", "RuneGlow")):
        result = scouting(model, values, START, evidence)
        rows.append(dict(**evidence, gross_vpi=result["gross_vpi"],
                         net_gain=result["net_gain"], scan=result["scan"]))
    csv_file("scouting.csv", rows)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    labels = ["".join(str(row[n]) for n in ("Footsteps", "TorchFlicker", "RuneGlow"))
              for row in rows]
    ax.bar(labels, [row["net_gain"] for row in rows],
           color=["#087f75" if row["scan"] else "#a24938" for row in rows])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(xlabel="Footsteps / Torch flicker / Rune glow", ylabel="Net value of scanning")
    save_plot("scouting.png", fig)
    return errors, rows


def sample_scene(rng):
    from bayesian_network import probability
    row = {}
    for name in CPTS:
        row[name] = 1
        row[name] = int(rng.random() < probability(name, row))
    return {n: row[n] for n in ("Footsteps", "TorchFlicker", "RuneGlow")}, tuple(row[n] for n in HIDDEN)


def simulate(scale, mode, seed):
    from vpi import ENTRY_PAYOFF
    seed_stream = Random(seed)
    model = DungeonMDP(scale)
    values, policy, _ = value_iteration(model)
    outcomes, scans = Counter(), 0
    returns = []
    for _ in range(500):
        rng = Random(seed_stream.getrandbits(64))
        s, total, discount = START, 0.0, 1.0
        evidence, hidden = sample_scene(rng)
        for _ in range(100):
            if mode != "mdp":
                reveal = (lambda: hidden) if mode == "evidence_and_scan" else None
                action, s, charge = choose_action(model, values, s, evidence, reveal)
                scans += bool(charge)
                if charge:
                    evidence.update(zip(HIDDEN, hidden))
            else:
                action, charge = policy[s], 0.0
            nxt, reward = model.sample(s, action, rng)
            if action == "advance":
                reward += ENTRY_PAYOFF[hidden]
                evidence, hidden = sample_scene(rng)
            total += discount * (reward + charge)
            discount *= GAMMA
            if nxt in TERMINALS:
                outcomes[nxt] += 1
                if nxt == "extracted" and (s.relic or action == "advance"):
                    outcomes["relic_extracted"] += 1
                break
            s = nxt
        else:
            outcomes["timeout"] += 1
        returns.append(total)
    return dict(scale=scale, mode=mode, episodes=500, scans=scans,
                extracted=outcomes["extracted"], defeated=outcomes["defeated"],
                relic_extracted=outcomes["relic_extracted"], timeout=outcomes["timeout"],
                mean_discounted_return=mean(returns))


def plot_simulation(rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    modes = {"mdp": "MDP", "evidence_only": "Evidence only",
             "evidence_and_scan": "Evidence + scan"}
    for mode, label in modes.items():
        sample = [r for r in rows if r["mode"] == mode]
        for ax, field in zip(axes, ("mean_discounted_return", "relic_extracted")):
            ax.plot([r["scale"] for r in sample], [r[field] for r in sample],
                    "o-", label=label)
    for ax, label in zip(axes, ("Mean discounted return", "Relic extractions / 500")):
        ax.set(xlabel="Danger multiplier", ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    save_plot("simulation.png", fig)


def plot_network():
    fig, ax = plt.subplots(figsize=(7, 3.3))
    positions = {
        "RoomType": (.5, .86), "BossAmbush": (.28, .52), "CursedChest": (.72, .52),
        "Footsteps": (.15, .16), "TorchFlicker": (.5, .16), "RuneGlow": (.85, .16),
    }
    for child, (parents, _) in CPTS.items():
        for parent in parents:
            ax.annotate("", xy=positions[child], xytext=positions[parent],
                        arrowprops=dict(arrowstyle="->", color="#526473",
                                        shrinkA=17, shrinkB=19, linewidth=1.4))
    for name, (x, y) in positions.items():
        color = "#12625f" if y < .2 else "#314d72"
        ax.text(x, y, name, ha="center", va="center", color="white", fontsize=11,
                bbox=dict(boxstyle="round,pad=.42", facecolor=color, edgecolor="none"))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    save_plot("bayesian_network.png", fig)


def export_model(model, values, policy):
    indexes = {s: i for i, s in enumerate((*model.states, *TERMINALS))}
    data = dict(gamma=GAMMA, start=indexes[START],
                states=[dict(label=asdict(s), value=values[s], policy=policy[s],
                             actions={a: [[p, indexes[n], r] for p, n, r in model.transitions[s, a]]
                                      for a in model.actions(s)}) for s in model.states]
                + [dict(label=t, value=0, policy="", actions={}) for t in TERMINALS])
    (OUT / "mdp_model.json").write_text(json.dumps(data))
    template = (ROOT / "explorer_template.html").read_text()
    (ROOT / "dungeon_explorer.html").write_text(template.replace("__MODEL__", json.dumps(data)))


def main():
    OUT.mkdir(exist_ok=True)
    model = DungeonMDP()
    values, policy, sweeps = value_iteration(model)
    values_pi, policy_pi, improvements = policy_iteration(model)
    export_model(model, values, policy)
    mdp_experiments(model, values, policy)
    errors, scans = scout_experiments(model, values)
    integrated = [simulate(scale, mode, 415) for scale in (.75, 1.0, 1.35)
                  for mode in ("mdp", "evidence_only", "evidence_and_scan")]
    csv_file("simulation.csv", integrated)
    plot_simulation(integrated)
    plot_network()
    learning = learning_experiments(model, values, policy)
    summary = dict(state_count=len(model.states)+len(TERMINALS), vi_sweeps=sweeps,
                   pi_rounds=improvements, start_value=values[START], start_action=policy[START],
                   pi_agreement=sum(policy[s]==policy_pi[s] for s in policy),
                   vi_pi_max_error=max(abs(values[s]-values_pi[s]) for s in policy),
                   max_inference_error=max(e["max_error"] for e in errors),
                   scan_evidence_count=sum(r["scan"] for r in scans), learning=learning,
                   simulation=integrated)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
