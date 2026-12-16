"""
agents/dyna.py: Dyna-Q (Sutton & Barto, Chapter 8).

Plain Q-learning learns only from what actually happens. Dyna-Q also keeps a
*model*: a notebook of "last time I did a in s, I got r and landed in s'".
After every real step it replays n random notebook entries as if they were
happening again, and learns from those too. That's "planning".

The museum is deterministic (the guard always walks the same loop), so the
notebook is exactly right and planning is basically free extra experience.
"""
from __future__ import annotations

from agents.tabular import QAgent


class DynaQAgent(QAgent):
    def __init__(self, encoder, n_planning: int = 10, **kw):
        kw.setdefault("rule", "q")
        super().__init__(encoder, **kw)
        self.n_planning = n_planning
        self.model: dict = {}          # (state_idx, a) -> (r, next_state_idx, done)
        self.keys: list = []           # same keys in a list, for fast random picks

    def update(self, s, a, r, s2, a2, done) -> float:
        i, i2 = self.enc(s), self.enc(s2)
        td = self._td(i, a, r, i2, a2, done)            # (a) learn from the real step
        key = (i, a)
        if key not in self.model:
            self.keys.append(key)
        self.model[key] = (r, i2, done)                # (b) write it in the notebook
        for _ in range(self.n_planning):               # (c) dream n times
            pi, pa = self.keys[self.rng.randrange(len(self.keys))]
            pr, pi2, pdone = self.model[(pi, pa)]
            self._td(pi, pa, pr, pi2, None, pdone)
        return td

    def _td(self, i, a, r, i2, a2, done):
        # planning always uses the Q-learning target (a2 is unknown in a dream)
        if a2 is None and self.rule != "q":
            saved, self.rule = self.rule, "q"
            out = super()._td(i, a, r, i2, a2, done)
            self.rule = saved
            return out
        return super()._td(i, a, r, i2, a2, done)
