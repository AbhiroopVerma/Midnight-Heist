"""
env.py: the rules of Midnight Heist. No pygame in here, ever.

The environment is a plain Python object with reset() and step(), so training
can run headless at full speed and the renderer just reads what happened.

State (what the agent sees):
    s = (thief_x, thief_y, guard_x, guard_y, guard_dir, search_phase, has_gold)
That's everything you need to predict the future, so the problem is Markov.
"""
from __future__ import annotations

import random

import config as cfg
from guards import LearnedGuard, PatrolGuard, Searchlight


# --------------------------------------------------------------------------
# Map parsing
# --------------------------------------------------------------------------
class Museum:
    """A parsed map: walls, spawn, gold, exit, statues, columns, shelves, searchlight."""

    BLOCKING = set("#PKCB")

    def __init__(self, name: str = cfg.DEFAULT_MAP):
        self.name = name
        self.spec = cfg.MAPS[name]
        rows = [r for r in self.spec["layout"].splitlines() if r.strip()]
        self.h, self.w = len(rows), len(rows[0])
        self.walls: set[tuple[int, int]] = set()
        self.statues, self.columns, self.shelves = [], [], []
        self.spawn = self.gold = self.exit = self.search = None
        for y, row in enumerate(rows):
            assert len(row) == self.w, f"{name}: row {y} has the wrong length"
            for x, ch in enumerate(row):
                if ch in self.BLOCKING:
                    self.walls.add((x, y))
                {"P": self.statues, "C": self.columns, "B": self.shelves}.get(ch, []).append((x, y))
                if ch == "K":
                    self.search = (x, y)
                elif ch == "S":
                    self.spawn = (x, y)
                elif ch == "$":
                    self.gold = (x, y)
                elif ch == "E":
                    self.exit = (x, y)
        assert self.spawn and self.gold and self.exit, f"{name} needs S, $ and E"
        self.rows = rows
        self.floor = [(x, y) for y in range(self.h) for x in range(self.w) if (x, y) not in self.walls]
        self._cone_cache: dict[tuple[int, int, int], frozenset] = {}

    def walkable(self, x: int, y: int) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h and (x, y) not in self.walls

    def cone(self, x: int, y: int, d: int) -> frozenset:
        key = (x, y, d)
        if key not in self._cone_cache:
            self._cone_cache[key] = frozenset(vision_cone(x, y, d, self))
        return self._cone_cache[key]


# --------------------------------------------------------------------------
# Line of sight + vision cone
# --------------------------------------------------------------------------
def line_of_sight(a: tuple[int, int], b: tuple[int, int], museum: Museum) -> bool:
    """True if no wall sits strictly between tile centres a and b.

    We walk along the straight line from a to b in small steps and check which
    tile we're standing on. Simple, and easy to reason about.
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
    """Tiles lit by a light at (gx, gy) facing gdir.

    Depth 1 is 1 tile wide, depth 2 is 3 wide, depth 3 is 5 wide (a triangle).
    Walls block light: a tile counts only if there's line of sight to it.
    """
    fx, fy = cfg.DIR_VEC[gdir]
    sx, sy = -fy, fx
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
    """One thief, one patrolling guard, one vault searchlight.

    step(thief_a) plays one full turn in this order:
      1. thief moves      2. gold pickup     3. escape?
      4. caught: walked into any light, or into the guard?
      5. guard acts, searchlight turns
      6. caught: did the new light land on the thief?
      7. timeout?
    """

    def __init__(self, map_name: str = cfg.DEFAULT_MAP, museum: Museum | None = None,
                 guard=None, max_steps: int | None = None, seed: int | None = None):
        self.museum = museum or Museum(map_name)
        spec = self.museum.spec
        if guard is None:
            guard = PatrolGuard(spec["patrol"]) if spec["patrol"] else LearnedGuard()
        self.guard = guard
        self.learned_guard = isinstance(guard, LearnedGuard)
        for gx, gy, _ in getattr(self.guard, "route", []):
            assert self.museum.walkable(gx, gy), f"patrol walks through a wall at {(gx, gy)}"
        self.search = Searchlight(self.museum.search, spec["hold"]) if self.museum.search else None
        if self.search and not self.learned_guard:
            assert len(self.guard.route) % self.search.period == 0, \
                "searchlight cycle must divide the patrol loop to stay in lockstep"
        self.max_steps = max_steps or spec["max_steps"]
        self.r_gold, self.r_step = cfg.R_GOLD, cfg.R_STEP     # tweakable for experiments
        self.shaping_k = 0.0                                   # potential-based shaping strength
        self.rng = random.Random(seed)
        self._starts = None
        self._dist = {"gold": self._bfs(self.museum.gold), "exit": self._bfs(self.museum.exit)}
        self.reset()

    # ---- state ------------------------------------------------------------
    def state(self) -> tuple:
        return (self.tx, self.ty, self.gx, self.gy, self.gdir, self.sphase, int(self.has_gold))

    def search_dir(self) -> int | None:
        return self.search.direction(self.sphase) if self.search else None

    def guard_cone(self) -> frozenset:
        return self.museum.cone(self.gx, self.gy, self.gdir)

    def search_cone(self) -> frozenset:
        if not self.search:
            return frozenset()
        return self.museum.cone(*self.search.pos, self.search_dir())

    def snapshot(self) -> dict:
        """Everything the renderer needs to draw one moment."""
        return dict(thief=(self.tx, self.ty), thief_dir=self.thief_dir,
                    guard=(self.gx, self.gy), guard_dir=self.gdir,
                    search_dir=self.search_dir(), search_phase=self.sphase,
                    has_gold=self.has_gold, steps=self.steps, done=self.done,
                    outcome=self.outcome, cone=self.guard_cone(), scone=self.search_cone())

    def seen(self, x=None, y=None) -> bool:
        t = (self.tx, self.ty) if x is None else (x, y)
        return t == (self.gx, self.gy) or t in self.guard_cone() or t in self.search_cone()

    # ---- potential-based shaping (Ng, Harada & Russell 1999) ------------------
    def _bfs(self, src):
        from collections import deque
        dist = {src: 0}
        q = deque([src])
        while q:
            x, y = q.popleft()
            for dx, dy in cfg.DIR_VEC:
                n = (x + dx, y + dy)
                if n not in dist and self.museum.walkable(*n):
                    dist[n] = dist[(x, y)] + 1
                    q.append(n)
        return dist

    def potential(self) -> float:
        """Phi(s) = -(walking distance still to go: to the gold, then out). Adding
        gamma*Phi(s') - Phi(s) to every reward is a 'compass' that points the
        thief at its goal without changing which policy is best.
        Two traps I fell into building this:
          - Phi must NOT be zeroed when the night ends, or getting caught far
            from the gold looks like progress.
          - Phi must measure the WHOLE remaining route. If it only measured
            distance to the current target, grabbing the gold would suddenly
            put the exit 30 tiles away and look like a huge step backwards."""
        # total walking distance still to cover: (to the gold, then to the exit)
        here = (self.tx, self.ty)
        if self.has_gold:
            left = self._dist["exit"].get(here, 60)
        else:
            left = self._dist["gold"].get(here, 60) + self._dist["exit"][self.museum.gold]
        return -self.shaping_k * left

    # ---- reset ------------------------------------------------------------
    def starts(self) -> list[tuple]:
        """Every (guard_x, guard_y, guard_dir, search_phase) the night can start
        from (the searchlight runs in lockstep with the guard's loop), minus
        the ones where the thief is spotted the moment it lands."""
        if self._starts is None:
            out = []
            if self.learned_guard:
                # a learning guard starts anywhere at least 5 steps from the skylight
                from_spawn = self._bfs(self.museum.spawn)
                cands = [(x, y, d, 0) for (x, y) in self.museum.floor for d in range(4)
                         if from_spawn.get((x, y), 0) >= 5 and (x, y) not in (self.museum.gold, self.museum.exit)]
            else:
                cands = []
                for i, (gx, gy, gd) in enumerate(self.guard.route):
                    ph = i % self.search.period if self.search else 0      # lockstep
                    cands.append((gx, gy, gd, ph))
            for gx, gy, gd, ph in cands:
                self.gx, self.gy, self.gdir, self.sphase = gx, gy, gd, ph
                if not self.seen(*self.museum.spawn):
                    out.append((gx, gy, gd, ph))
            self._starts = out
        return self._starts

    def reset(self, start: tuple | None = None) -> tuple:
        """Start a new night. The guard and the searchlight start at a random
        point of their cycles, so the thief can't memorise one timeline."""
        self.tx, self.ty = self.museum.spawn
        self.thief_dir = cfg.S
        self.has_gold = False
        self.steps = 0
        self.done = False
        self.outcome = None
        if start is None:
            start = self.rng.choice(self.starts())
        self.gx, self.gy, self.gdir, self.sphase = start
        return self.state()

    # ---- one turn ---------------------------------------------------------
    def step(self, thief_a: int, guard_a: int | None = None):
        assert not self.done, "episode is over, call reset()"
        if self.shaping_k:
            phi0 = self.potential()
            s2, r, done, info = self._step(thief_a, guard_a)
            info["shaping"] = cfg.GAMMA * self.potential() - phi0
            return s2, r + info["shaping"], done, info
        return self._step(thief_a, guard_a)

    def _step(self, thief_a: int, guard_a: int | None = None):
        m = self.museum
        r = self.r_step
        info = {"bumped": False, "gold": False, "outcome": None,
                "caught_by": None, "guard_action": None}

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
            r += self.r_gold
            info["gold"] = True

        # 3. escape: checked before anyone else moves
        if self.has_gold and (self.tx, self.ty) == m.exit:
            return self._end(r + cfg.R_ESCAPE, "escape", info)

        # 4. walked into the light (or into the guard)
        who = self._who_sees()
        if who:
            info["caught_by"] = who
            return self._end(r + cfg.R_CAUGHT, "caught", info)

        # 5. guard acts, searchlight turns
        if guard_a is None:
            guard_a = self.guard.act(self.state())   # a learning guard's action is passed in
        info["guard_action"] = guard_a
        if guard_a == cfg.TURN:
            self.gdir = (self.gdir + 1) % 4
        else:
            dx, dy = cfg.ACTION_VEC[guard_a]
            self.gdir = cfg.ACTION_TO_DIR[guard_a]
            if m.walkable(self.gx + dx, self.gy + dy):
                self.gx += dx
                self.gy += dy
        if self.search:
            self.sphase = (self.sphase + 1) % self.search.period

        # 6. did the new light land on the thief?
        who = self._who_sees()
        if who:
            info["caught_by"] = who
            return self._end(r + cfg.R_CAUGHT, "caught", info)

        # 7. timeout
        self.steps += 1
        if self.steps >= self.max_steps:
            return self._end(r, "timeout", info, count_step=False)
        return self.state(), r, False, info

    def _who_sees(self):
        t = (self.tx, self.ty)
        if t == (self.gx, self.gy) or t in self.guard_cone():
            return "guard"
        if t in self.search_cone():
            return "searchlight"
        return None

    def _end(self, r, outcome, info, count_step=True):
        if count_step:
            self.steps += 1
        self.done = True
        self.outcome = outcome
        info["outcome"] = outcome
        return self.state(), r, True, info
