"""
guards.py: guard policies.

Phase 1-2 uses PatrolGuard: it walks the row-3 corridor back and forth and
stops at each end to look around. Its next action depends only on where it
stands and which way it faces, which keeps the thief's problem Markov.
"""
from __future__ import annotations

import config as cfg


class PatrolGuard:
    """Walks y=3 from x=1 to x=8 and back.

    At the east end it looks South (down the right column), then turns West.
    At the west end it looks North (up toward the skylight!), then turns East.
    One full loop = 7 moves + 2 turns + 7 moves + 2 turns = 18 steps.
    """

    def __init__(self, y: int = 3, x_min: int = 1, x_max: int = 8):
        self.y, self.x_min, self.x_max = y, x_min, x_max
        self.route = self._build_route()

    def act(self, state) -> int:
        _, _, gx, gy, gdir, _ = state
        if gdir == cfg.E:
            return cfg.TURN if gx >= self.x_max else 3      # move E
        if gdir == cfg.W:
            return cfg.TURN if gx <= self.x_min else 2      # move W
        return cfg.TURN                                     # facing N or S: keep turning

    def _build_route(self) -> list[tuple[int, int, int]]:
        """Simulate one loop to list every (x, y, dir) the guard passes through."""
        x, d = self.x_min, cfg.E
        route = []
        while True:
            route.append((x, self.y, d))
            a = self.act((0, 0, x, self.y, d, 0))
            if a == cfg.TURN:
                d = (d + 1) % 4
            else:
                x += cfg.ACTION_VEC[a][0]
                d = cfg.ACTION_TO_DIR[a]
            if (x, self.y, d) == route[0]:
                return route

    def starts(self, museum) -> list[tuple[int, int, int]]:
        """Every point of the patrol where the thief isn't already spotted at spawn."""
        ok = []
        for gx, gy, gd in self.route:
            if museum.spawn not in museum.cone(gx, gy, gd) and museum.spawn != (gx, gy):
                ok.append((gx, gy, gd))
        return ok
