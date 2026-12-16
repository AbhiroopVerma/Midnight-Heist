"""
env.py: the rules of Midnight Heist. No pygame in here, ever.

The environment is a plain Python object with reset() and step(), so training
can run headless at full speed and the renderer just reads what happened.

State (what the agent sees):
    s = (thief_x, thief_y, guard_x, guard_y, guard_dir, has_gold)
That's everything you need to predict the future, so the problem is Markov.
"""
from __future__ import annotations

import random

import config as cfg


# --------------------------------------------------------------------------
# Map parsing
# --------------------------------------------------------------------------
class Museum:
    """A parsed map: walls, spawn, gold, exit. Immutable after creation."""

    def __init__(self, map_str: str = cfg.MUSEUM):
        rows = [r for r in map_str.splitlines() if r.strip()]
        self.h = len(rows)
        self.w = len(rows[0])
        self.walls: set[tuple[int, int]] = set()
        self.spawn = self.gold = self.exit = None
        for y, row in enumerate(rows):
            assert len(row) == self.w, f"row {y} has the wrong length"
            for x, ch in enumerate(row):
                if ch == "#":
                    self.walls.add((x, y))
                elif ch == "S":
                    self.spawn = (x, y)
                elif ch == "$":
                    self.gold = (x, y)
                elif ch == "E":
                    self.exit = (x, y)
        assert self.spawn and self.gold and self.exit, "map needs S, $ and E"
        self.floor = [(x, y) for y in range(self.h) for x in range(self.w)
                      if (x, y) not in self.walls]
        # Cones never change for a given (x, y, dir), so compute them once.
        self._cone_cache: dict[tuple[int, int, int], frozenset] = {}

    def walkable(self, x: int, y: int) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h and (x, y) not in self.walls

    def cone(self, gx: int, gy: int, gdir: int) -> frozenset:
        key = (gx, gy, gdir)
        if key not in self._cone_cache:
            self._cone_cache[key] = frozenset(vision_cone(gx, gy, gdir, self))
        return self._cone_cache[key]


# --------------------------------------------------------------------------
# Line of sight + vision cone
# --------------------------------------------------------------------------
def line_of_sight(a: tuple[int, int], b: tuple[int, int], museum: Museum) -> bool:
    """True if no wall sits strictly between tile centres a and b.

    We walk along the straight line from a to b in small steps and check which
    tile we're standing on. Simple, symmetric, and easy to reason about.
    """
    (x0, y0), (x1, y1) = a, b
    n = 4 * max(abs(x1 - x0), abs(y1 - y0))
    for i in range(1, n):
        t = i / n
        tx = int(x0 + (x1 - x0) * t + 0.5)
        ty = int(y0 + (y1 - y0) * t + 0.5)
        if (tx, ty) in (a, b):
            continue
        if (tx, ty) in museum.walls:
            return False
    return True


def vision_cone(gx: int, gy: int, gdir: int, museum: Museum) -> set[tuple[int, int]]:
    """Tiles the guard's flashlight lights up.

    Depth 1 is 1 tile wide, depth 2 is 3 wide, depth 3 is 5 wide (a triangle).
    Walls block light: a tile counts only if there's line of sight to it.
    """
    fx, fy = cfg.DIR_VEC[gdir]
    sx, sy = -fy, fx                      # perpendicular ("sideways") vector
    lit = set()
    for k in range(1, cfg.CONE_DEPTH + 1):
        for l in range(-(k - 1), k):
            x, y = gx + k * fx + l * sx, gy + k * fy + l * sy
            if museum.walkable(x, y) and line_of_sight((gx, gy), (x, y), museum):
                lit.add((x, y))
    return lit


# --------------------------------------------------------------------------
# The environment
# --------------------------------------------------------------------------
class HeistEnv:
    """One thief, one guard, one museum.

    step(thief_a) plays one full turn in this order:
      1. thief moves      2. gold pickup     3. escape?
      4. caught walking into the light?      5. guard acts
      6. caught by the guard's new light?    7. timeout?
    """

    def __init__(self, museum: Museum | None = None, guard=None,
                 max_steps: int = cfg.MAX_STEPS, seed: int | None = None):
        self.museum = museum or Museum()
        self.guard = guard                    # a policy object with .act(state)
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.reset()

    # ---- state ------------------------------------------------------------
    def state(self) -> tuple:
        return (self.tx, self.ty, self.gx, self.gy, self.gdir, int(self.has_gold))

    def snapshot(self) -> dict:
        """Everything the renderer needs to draw one moment."""
        return dict(thief=(self.tx, self.ty), thief_dir=self.thief_dir,
                    guard=(self.gx, self.gy), guard_dir=self.gdir,
                    has_gold=self.has_gold, steps=self.steps, done=self.done,
                    outcome=self.outcome,
                    cone=self.museum.cone(self.gx, self.gy, self.gdir))

    def cone(self) -> frozenset:
        return self.museum.cone(self.gx, self.gy, self.gdir)

    def thief_seen(self) -> bool:
        t = (self.tx, self.ty)
        return t == (self.gx, self.gy) or t in self.cone()

    # ---- reset ------------------------------------------------------------
    def reset(self, guard_start: tuple[int, int, int] | None = None) -> tuple:
        """Start a new night. The guard starts somewhere on its patrol so the
        thief can't just memorise one fixed timeline."""
        self.tx, self.ty = self.museum.spawn
        self.thief_dir = cfg.S
        self.has_gold = False
        self.steps = 0
        self.done = False
        self.outcome = None
        if guard_start is None:
            starts = self.guard.starts(self.museum) if self.guard else [(1, 3, cfg.E)]
            guard_start = self.rng.choice(starts)
        self.gx, self.gy, self.gdir = guard_start
        return self.state()

    # ---- one turn ---------------------------------------------------------
    def step(self, thief_a: int, guard_a: int | None = None):
        assert not self.done, "episode is over, call reset()"
        m = self.museum
        r = cfg.R_STEP
        info = {"bumped": False, "gold": False, "outcome": None,
                "caught_when": None, "guard_action": None}

        # 1. thief moves (or bumps a wall, or waits)
        if thief_a != cfg.WAIT:
            dx, dy = cfg.ACTION_VEC[thief_a]
            self.thief_dir = cfg.ACTION_TO_DIR[thief_a]
            if m.walkable(self.tx + dx, self.ty + dy):
                self.tx += dx
                self.ty += dy
            else:
                info["bumped"] = True

        # 2. gold pickup
        if not self.has_gold and (self.tx, self.ty) == m.gold:
            self.has_gold = True
            r += cfg.R_GOLD
            info["gold"] = True

        # 3. escape: checked before the guard moves
        if self.has_gold and (self.tx, self.ty) == m.exit:
            return self._end(r + cfg.R_ESCAPE, "escape", info)

        # 4. walked into the light (or into the guard)
        if self.thief_seen():
            info["caught_when"] = "thief_moved"
            return self._end(r + cfg.R_CAUGHT, "caught", info)

        # 5. guard acts
        if guard_a is None:
            guard_a = self.guard.act(self.state()) if self.guard else cfg.TURN
        info["guard_action"] = guard_a
        if guard_a == cfg.TURN:
            self.gdir = (self.gdir + 1) % 4
        else:
            dx, dy = cfg.ACTION_VEC[guard_a]
            self.gdir = cfg.ACTION_TO_DIR[guard_a]
            if m.walkable(self.gx + dx, self.gy + dy):
                self.gx += dx
                self.gy += dy

        # 6. did the guard's new light (or body) land on the thief?
        if self.thief_seen():
            info["caught_when"] = "guard_moved"
            return self._end(r + cfg.R_CAUGHT, "caught", info)

        # 7. timeout
        self.steps += 1
        if self.steps >= self.max_steps:
            return self._end(r, "timeout", info, count_step=False)
        return self.state(), r, False, info

    def _end(self, r, outcome, info, count_step=True):
        if count_step:
            self.steps += 1
        self.done = True
        self.outcome = outcome
        info["outcome"] = outcome
        return self.state(), r, True, info

    # ---- helpers used by the renderer / overlays --------------------------
    def thief_moves_into_light(self) -> bool:
        """Would any single move from here put the thief in the current light?
        Used for the orange danger ring."""
        cone = self.cone()
        for a in range(4):
            dx, dy = cfg.ACTION_VEC[a]
            nx, ny = self.tx + dx, self.ty + dy
            if self.museum.walkable(nx, ny) and ((nx, ny) in cone or (nx, ny) == (self.gx, self.gy)):
                return True
        return False
