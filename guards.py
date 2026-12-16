"""
guards.py: the museum's security.

PatrolGuard  walks a loop of waypoints, turning clockwise at corners.
Searchlight  a fixed turret in the vault that turns N -> E -> S -> W.

Both are deterministic, and the guard's next action depends only on where it
stands and which way it faces. That keeps the thief's problem Markov.
"""
from __future__ import annotations

import config as cfg


def _dir_towards(a, b):
    (x0, y0), (x1, y1) = a, b
    if x1 > x0:
        return cfg.E
    if x1 < x0:
        return cfg.W
    if y1 > y0:
        return cfg.S
    return cfg.N


class PatrolGuard:
    def __init__(self, waypoints):
        self.waypoints = list(waypoints)
        self.route, self.next_action = self._build_route()
        self.index = {st: i for i, st in enumerate(self.route)}

    def _build_route(self):
        """Walk the loop once and record every (x, y, dir) plus the action taken there."""
        wps = self.waypoints
        x, y = wps[0]
        d = _dir_towards(wps[0], wps[1])
        k = 1
        route, nxt = [], {}
        while True:
            state = (x, y, d)
            if state in nxt:
                return route, nxt
            want = _dir_towards((x, y), wps[k])
            if d != want:
                a = cfg.TURN
                d2 = (d + 1) % 4
                x2, y2 = x, y
            else:
                a = {cfg.N: 0, cfg.S: 1, cfg.W: 2, cfg.E: 3}[d]
                dx, dy = cfg.DIR_VEC[d]
                x2, y2, d2 = x + dx, y + dy, d
            route.append(state)
            nxt[state] = a
            x, y, d = x2, y2, d2
            if (x, y) == wps[k]:
                k = (k + 1) % len(wps)

    def act(self, state) -> int:
        return self.next_action[(state[2], state[3], state[4])]

    def starts(self, museum=None):
        return list(self.route)


class Searchlight:
    """Turns clockwise one quarter every `hold` steps. phase in [0, 4*hold)."""

    def __init__(self, pos, hold):
        self.pos, self.hold = pos, hold
        self.period = 4 * hold

    def direction(self, phase: int) -> int:
        return (phase // self.hold) % 4


class LearnedGuard:
    """Placeholder for a guard with a brain (Phase 3): its actions come from an
    agent and are passed into env.step(thief_a, guard_a)."""

    def act(self, state):
        raise RuntimeError("a learning guard's action must be passed to env.step(thief_a, guard_a)")
