"""Model-free tabular Q-learning using an environment step callback."""
from random import Random
from mdp import State


def train(states, actions, step, seed, strategy, episodes=16000, gamma=0.94):
    rng = Random(seed)
    initial = 10.0 if strategy == "optimistic" else 0.0
    q = {(s, a): initial for s in states for a in actions(s)}
    visits = dict.fromkeys(q, 0)
    returns = []
    for episode in range(episodes):
        state = rng.choice(states)
        total, discount = 0.0, 1.0
        epsilon = max(0.03, 0.8 * (1 - episode / (episodes * 0.75)))
        for _ in range(100):
            legal = actions(state)
            best = max(q[state, a] for a in legal)
            if strategy == "epsilon_decay" and rng.random() < epsilon:
                action = rng.choice(legal)
            else:
                action = rng.choice([a for a in legal if q[state, a] == best])
            nxt, reward = step(state, action, rng)
            terminal = not isinstance(nxt, State)
            future = 0.0 if terminal else max(q[nxt, a] for a in actions(nxt))
            key = (state, action)
            visits[key] += 1
            q[key] += visits[key] ** -0.65 * (reward + gamma * future - q[key])
            total += discount * reward
            discount *= gamma
            if terminal:
                break
            state = nxt
        returns.append(total)
    policy = {s: max(actions(s), key=lambda a: q[s, a]) for s in states}
    return policy, returns
