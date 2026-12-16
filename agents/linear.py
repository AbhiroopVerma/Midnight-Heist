"""
agents/linear.py: Phase 4. A thief whose whole brain is 14 numbers.

    q(s, a) = w . x(s, a)

Semi-gradient Q-learning (S&B 10.1, with the Q-learning target):

    w <- w + alpha * [ r + gamma * max_a' q(s', a') - q(s, a) ] * x(s, a)

The gradient of a linear function w.r.t. w is just x, so the whole update is
one line of numpy. Because x means the same thing on every map, the same
weights can be dropped into a museum the thief has never seen.
"""
from __future__ import annotations

import random

import numpy as np

import config as cfg
from features import F, NAMES, features


class LinearAgent:
    kind = "linear"

    def __init__(self, museum=None, alpha=0.01, gamma=cfg.GAMMA, eps=0.2, seed=None, rule="q"):
        self.m = museum
        self.w = np.zeros(F)
        self.alpha, self.gamma, self.eps, self.rule = alpha, gamma, eps, rule
        self.rng = random.Random(seed)
        self.meta = {}
        self._cache_key, self._cache_X = None, None

    def bind(self, museum):
        """Point the same brain at another museum (that's the whole trick of Phase 4)."""
        self.m = museum
        self._cache_key = None
        return self

    # ---- values -------------------------------------------------------------
    def X(self, s):
        if s != self._cache_key:
            self._cache_key, self._cache_X = s, features(self.m, s)
        return self._cache_X

    def q(self, s) -> np.ndarray:
        return self.X(s) @ self.w

    def explain(self, s, a, top=4):
        """The biggest reasons behind q(s, a): [(feature, contribution), ...]."""
        contrib = self.X(s)[a] * self.w
        idx = np.argsort(-np.abs(contrib))
        return [(NAMES[i], float(contrib[i])) for i in idx[:top] if abs(contrib[i]) > 1e-3]

    # ---- acting -------------------------------------------------------------
    def act(self, s, greedy=False) -> int:
        if not greedy and self.rng.random() < self.eps:
            return self.rng.randrange(cfg.N_ACTIONS)
        q = self.q(s)
        best = np.flatnonzero(q >= q.max() - 1e-9)
        return int(best[0]) if len(best) == 1 else int(self.rng.choice(list(best)))

    # ---- learning -----------------------------------------------------------
    def update(self, s, a, r, s2, a2, done) -> float:
        x = self.X(s)[a].copy()
        q_sa = float(x @ self.w)
        if done:
            target = r
        elif self.rule == "sarsa":
            target = r + self.gamma * float(self.q(s2)[a2])
        else:
            target = r + self.gamma * float(self.q(s2).max())
        td = target - q_sa
        self.w += self.alpha * td * x
        return td

    # ---- saving -------------------------------------------------------------
    def save(self, path, **extra):
        np.savez(path, w=self.w, names=np.array(NAMES), kind="linear", rule=self.rule, **extra)

    @classmethod
    def load(cls, path, museum=None):
        d = np.load(path, allow_pickle=False)
        ag = cls(museum, eps=0.0, rule=str(d["rule"]))
        ag.w = d["w"].astype(np.float64)
        ag.meta = {k: d[k] for k in d.files if k not in ("w", "names", "kind", "rule")}
        return ag
