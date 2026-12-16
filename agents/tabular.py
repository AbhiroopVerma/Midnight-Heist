"""
agents/tabular.py: a Q-table agent.

One class, three learning rules (pick with `rule=`):

  'q'        Q-learning     target = r + gamma * max_a' Q(s', a')
  'sarsa'    SARSA          target = r + gamma * Q(s', a')        (a' = what you'll actually do)
  'expected' Expected SARSA target = r + gamma * E_pi[Q(s', .)]

If the episode ended (done=True) the target is just r: there's no future.
"""
from __future__ import annotations

import numpy as np

import config as cfg


class QAgent:
    # (thief_x, thief_y, guard_x, guard_y, guard_dir, has_gold, action)
    SHAPE = (10, 10, 10, 10, 4, 2, cfg.N_ACTIONS)

    def __init__(self, alpha=cfg.ALPHA, gamma=cfg.GAMMA, eps=cfg.EPS_START,
                 rule="q", seed=None, shape=SHAPE):
        assert rule in ("q", "sarsa", "expected")
        self.Q = np.zeros(shape, dtype=np.float64)
        self.alpha, self.gamma, self.eps, self.rule = alpha, gamma, eps, rule
        self.n_actions = shape[-1]
        self.rng = np.random.default_rng(seed)

    # ---- acting -----------------------------------------------------------
    def greedy(self, s) -> int:
        """Best action, ties broken at random (important when Q is all zeros)."""
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(best[0]) if len(best) == 1 else int(self.rng.choice(best))

    def act(self, s, greedy: bool = False) -> int:
        """Epsilon-greedy: explore with probability eps, otherwise exploit."""
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(s)

    # ---- learning ---------------------------------------------------------
    def update(self, s, a, r, s2, a2, done) -> float:
        """One TD update. Returns the TD error (how surprised we were)."""
        sa = s + (a,)
        if done:
            target = r
        elif self.rule == "q":
            target = r + self.gamma * self.Q[s2].max()
        elif self.rule == "sarsa":
            target = r + self.gamma * self.Q[s2 + (a2,)]
        else:  # expected SARSA: average over what epsilon-greedy would do
            q2 = self.Q[s2]
            probs = np.full(self.n_actions, self.eps / self.n_actions)
            probs[np.flatnonzero(q2 == q2.max())] += (1 - self.eps) / len(np.flatnonzero(q2 == q2.max()))
            target = r + self.gamma * float(probs @ q2)
        td = target - self.Q[sa]
        self.Q[sa] += self.alpha * td
        return float(td)

    # ---- saving -----------------------------------------------------------
    def save(self, path: str, **extra):
        np.savez_compressed(path, Q=self.Q, rule=self.rule, **extra)

    @classmethod
    def load(cls, path: str) -> "QAgent":
        data = np.load(path, allow_pickle=False)
        agent = cls(rule=str(data["rule"]), eps=0.0, shape=data["Q"].shape)
        agent.Q = data["Q"]
        agent.meta = {k: data[k] for k in data.files if k not in ("Q", "rule")}
        return agent
