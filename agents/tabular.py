"""
agents/tabular.py: a Q-table agent.

One class, three learning rules (pick with `rule=`):

  'q'        Q-learning      target = r + gamma * max_a' Q(s', a')
  'sarsa'    SARSA           target = r + gamma * Q(s', a')         (a' = what you'll actually do)
  'expected' Expected SARSA  target = r + gamma * E_pi[ Q(s', .) ]

If the episode ended (done=True) the target is just r: there's no future.

The table is indexed through an *encoder* that squeezes the env state into
small integer coordinates. The guard always walks the same loop, so instead of
(guard_x, guard_y, guard_dir) we store "how far along the loop it is". Same
information, a much smaller table.
"""
from __future__ import annotations

import random

import numpy as np

import config as cfg


class RouteEncoder:
    """(tx, ty, ..., has_gold, gems, w) -> (tx, ty, w, has_gold[, gems]).

    All the scripted security runs off one clock w, so w tells you where every
    guard, searchlight and laser is. Same information, a much smaller table.
    (On the single-guard maps w is exactly "how far along its loop the guard is".)
    """

    name = "route"

    def __init__(self, env):
        m = env.museum
        self.gems = len(m.gems)
        self.shape = (m.w, m.h, m.L, 2) + ((2 ** self.gems,) if self.gems else ())

    def __call__(self, s):
        if self.gems:
            return (s[0], s[1], s[8], s[6], s[7])
        return (s[0], s[1], s[8], s[6])


class FullEncoder:
    """(tx, ty, gx, gy, gdir, search_phase, gold) -> everything except the phase.
    Used when the guard has a brain (Phase 3): no fixed loop to index into."""

    name = "full"

    def __init__(self, env):
        w, h = env.museum.w, env.museum.h
        self.shape = (w, h, w, h, 4, 2)

    def __call__(self, s):
        return (s[0], s[1], s[2], s[3], s[4], s[6])


def encoder_for(env):
    return FullEncoder(env) if env.learned_guard else RouteEncoder(env)


class QAgent:
    def __init__(self, encoder, alpha=cfg.ALPHA, gamma=cfg.GAMMA, eps=cfg.EPS_START,
                 rule="q", seed=None, q_init=0.0):
        assert rule in ("q", "sarsa", "expected")
        self.enc = encoder
        # q_init > 0 = "optimistic initial values" (S&B 2.6): every untried move
        # looks great until proven otherwise, so the agent goes and tries it.
        dtype = np.float32 if encoder.name == "full" else np.float64     # full tables are big
        self.Q = np.full(encoder.shape + (cfg.N_ACTIONS,), q_init, dtype=dtype)
        self.alpha, self.gamma, self.eps, self.rule = alpha, gamma, eps, rule
        self.n_actions = cfg.N_ACTIONS
        self.rng = random.Random(seed)
        self.meta = {}

    # ---- acting -----------------------------------------------------------
    def q(self, s) -> np.ndarray:
        """The 5 action values for env state s."""
        return self.Q[self.enc(s)]

    def _greedy_idx(self, i) -> int:
        q = self.Q[i]
        m = q.max()
        best = [a for a in range(self.n_actions) if q[a] == m]   # ties broken at random
        return best[0] if len(best) == 1 else self.rng.choice(best)

    def act(self, s, greedy: bool = False) -> int:
        """Epsilon-greedy: explore with probability eps, otherwise exploit."""
        if not greedy and self.rng.random() < self.eps:
            return self.rng.randrange(self.n_actions)
        return self._greedy_idx(self.enc(s))

    # ---- learning ---------------------------------------------------------
    def update(self, s, a, r, s2, a2, done) -> float:
        """One TD update on a real transition. Returns the TD error."""
        return self._td(self.enc(s), a, r, self.enc(s2), a2, done)

    def _td(self, i, a, r, i2, a2, done) -> float:
        if done:
            target = r
        elif self.rule == "q":
            target = r + self.gamma * self.Q[i2].max()
        elif self.rule == "sarsa":
            target = r + self.gamma * self.Q[i2][a2]
        else:  # expected SARSA: average over what epsilon-greedy would do
            q2 = self.Q[i2]
            best = np.flatnonzero(q2 == q2.max())
            probs = np.full(self.n_actions, self.eps / self.n_actions)
            probs[best] += (1 - self.eps) / len(best)
            target = r + self.gamma * float(probs @ q2)
        sa = i + (a,)
        td = target - self.Q[sa]
        self.Q[sa] += self.alpha * td
        return float(td)

    # ---- saving -----------------------------------------------------------
    def save(self, path: str, **extra):
        np.savez_compressed(path, Q=self.Q, rule=self.rule, encoder=self.enc.name, **extra)

    @classmethod
    def load(cls, path: str, env) -> "QAgent":
        data = np.load(path, allow_pickle=False)
        enc = FullEncoder(env) if str(data.get("encoder", "route")) == "full" else RouteEncoder(env)
        if tuple(data["Q"].shape[:-1]) != enc.shape:
            raise SystemExit(f"{path} was trained on a different map. Train it again for this map.")
        agent = cls(enc, rule=str(data["rule"]), eps=0.0)
        agent.Q = data["Q"]
        agent.meta = {k: data[k] for k in data.files if k not in ("Q", "rule", "encoder")}
        return agent
