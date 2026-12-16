"""
env.py: the rules of Midnight Heist. No pygame in here, ever.

The environment is a plain Python object with reset() and step(), so training
can run headless at full speed and the renderer just reads what happened.

All scripted security (patrolling guards, searchlights, laser grids) runs off
ONE world clock w. Each map precomputes a timeline: for every w, where every
guard stands, where every searchlight points, which lasers are on, and the set
of tiles you'd get caught on. Stepping the world = w + 1.

State (what the agents see):
    s = (thief_x, thief_y, guard_x, guard_y, guard_dir, search_phase, has_gold, gems, w)
      guard_* / search_phase describe the FIRST guard / searchlight (handy for the HUD),
      gems is a bitmask of bonus jewels already taken, w is the world clock.
"""
from __future__ import annotations

import math
import random
from collections import deque

import config as cfg
from guards import LearnedGuard, PatrolGuard, Searchlight


# --------------------------------------------------------------------------
# Line of sight + vision cone
# --------------------------------------------------------------------------
def line_of_sight(a, b, museum) -> bool:
    """True if no wall sits strictly between tile centres a and b.
    We walk along the straight line from a to b in small steps."""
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


def vision_cone(gx, gy, gdir, museum) -> set:
    """Tiles lit by a light at (gx, gy) facing gdir: a triangle 1, 3, 5 tiles
    wide at depth 1, 2, 3. Walls block light (line of sight)."""
    fx, fy = cfg.DIR_VEC[gdir]
    sx, sy = -fy, fx
    lit = set()
    for k in range(1, cfg.CONE_DEPTH + 1):
        for l in range(-(k - 1), k):
            x, y = gx + k * fx + l * sx, gy + k * fy + l * sy
            if museum.walkable(x, y) and line_of_sight((gx, gy), (x, y), museum):
                lit.add((x, y))
    return lit


def bfs(museum, src):
    dist = {src: 0}
    q = deque([src])
    while q:
        x, y = q.popleft()
        for dx, dy in cfg.DIR_VEC:
            n = (x + dx, y + dy)
            if n not in dist and museum.walkable(*n):
                dist[n] = dist[(x, y)] + 1
                q.append(n)
    return dist


# --------------------------------------------------------------------------
# A map + its security timeline
# --------------------------------------------------------------------------
class World:
    """Everything scripted at one tick of the clock."""
    __slots__ = ("guards", "lights", "lasers_on", "laser_tiles", "guard_lit", "search_lit", "lit")


class Museum:
    BLOCKING = set("#PKCB")
    LASERS = set("abcd")

    def __init__(self, name: str = cfg.DEFAULT_MAP):
        self.name = name
        self.spec = spec = cfg.MAPS[name]
        rows = [r for r in spec["layout"].splitlines() if r.strip()]
        self.h, self.w = len(rows), len(rows[0])
        self.walls: set = set()
        self.statues, self.columns, self.shelves, self.turrets, self.gems = [], [], [], [], []
        self.laser_tiles: dict = {}
        self.spawn = self.gold = self.exit = None
        for y, row in enumerate(rows):
            assert len(row) == self.w, f"{name}: row {y} has the wrong length"
            for x, ch in enumerate(row):
                if ch in self.BLOCKING:
                    self.walls.add((x, y))
                {"P": self.statues, "C": self.columns, "B": self.shelves, "K": self.turrets,
                 "*": self.gems}.get(ch, []).append((x, y))
                if ch in self.LASERS:
                    self.laser_tiles.setdefault(ch, []).append((x, y))
                elif ch == "S":
                    self.spawn = (x, y)
                elif ch == "$":
                    self.gold = (x, y)
                elif ch == "E":
                    self.exit = (x, y)
        assert self.spawn and self.gold and self.exit, f"{name} needs S, $ and E"
        self.rows = rows
        self.search = self.turrets[0] if self.turrets else None          # the first one, for old code
        self.floor = [(x, y) for y in range(self.h) for x in range(self.w) if (x, y) not in self.walls]
        self._cone_cache: dict = {}

        # ---- security ----------------------------------------------------
        patrols = spec.get("patrols") or ([spec["patrol"]] if spec.get("patrol") else [])
        self.learned = not patrols
        self.patrols = [PatrolGuard(w) for w in patrols]
        self.patrol_offsets = spec.get("patrol_offsets", [0] * len(self.patrols))
        for p in self.patrols:
            for gx, gy, _ in p.route:
                assert self.walkable(gx, gy), f"{name}: a patrol walks through a wall at {(gx, gy)}"
        holds = spec.get("holds") or [spec.get("hold", 2)] * len(self.turrets)
        self.searchlights = [Searchlight(pos, h) for pos, h in zip(self.turrets, holds)]
        self.search_offsets = spec.get("search_offsets", [0] * len(self.turrets))
        self.lasers = spec.get("lasers", {})                       # group -> (period, on_steps, offset)
        periods = [len(p.route) for p in self.patrols] + [s.period for s in self.searchlights]
        periods += [self.lasers[g][0] for g in self.laser_tiles]
        self.L = 1
        for p in periods:
            self.L = self.L * p // math.gcd(self.L, p)
        self.timeline = [self._world(w) for w in range(self.L)]

        # ---- distances (for features, shaping and starts) -----------------
        self.d_gold, self.d_exit, self.d_spawn = bfs(self, self.gold), bfs(self, self.exit), bfs(self, self.spawn)
        self.d_gems = [bfs(self, g) for g in self.gems]

    def walkable(self, x, y) -> bool:
        return 0 <= x < self.w and 0 <= y < self.h and (x, y) not in self.walls

    def cone(self, x, y, d) -> frozenset:
        key = (x, y, d)
        if key not in self._cone_cache:
            self._cone_cache[key] = frozenset(vision_cone(x, y, d, self))
        return self._cone_cache[key]

    def _world(self, w) -> World:
        wd = World()
        wd.guards = []
        guard_lit = set()
        for p, off in zip(self.patrols, self.patrol_offsets):
            gx, gy, gd = p.route[(w + off) % len(p.route)]
            wd.guards.append((gx, gy, gd))
            guard_lit |= self.cone(gx, gy, gd)
            guard_lit.add((gx, gy))
        wd.lights = []
        search_lit = set()
        for s, off in zip(self.searchlights, self.search_offsets):
            ph = (w + off) % s.period
            d = s.direction(ph)
            wd.lights.append((s.pos, d, ph))
            search_lit |= self.cone(*s.pos, d)
        wd.lasers_on = {g: ((w + self.lasers[g][2]) % self.lasers[g][0]) < self.lasers[g][1]
                        for g in self.laser_tiles}
        wd.laser_tiles = frozenset(t for g, tiles in self.laser_tiles.items() if wd.lasers_on[g] for t in tiles)
        wd.guard_lit, wd.search_lit = frozenset(guard_lit), frozenset(search_lit)
        wd.lit = frozenset(guard_lit | search_lit | wd.laser_tiles)
        return wd


# --------------------------------------------------------------------------
# The environment
# --------------------------------------------------------------------------
class HeistEnv:
    """One thief vs the museum's security.

    step(thief_a) plays one full turn in this order:
      1. thief moves         2. gold / jewel pickup      3. escape?
      4. caught: standing in any light, on a laser, or on a guard?
      5. security moves (the clock ticks; a learning guard takes its action)
      6. caught: did the new light land on the thief?
      7. timeout?
    """

    def __init__(self, map_name: str = cfg.DEFAULT_MAP, museum: Museum | None = None,
                 guard=None, max_steps: int | None = None, seed: int | None = None):
        self.museum = museum or Museum(map_name)
        m = self.museum
        self.learned_guard = m.learned
        self.guard = LearnedGuard() if m.learned else m.patrols[0]
        self.search = m.searchlights[0] if m.searchlights else None
        self.max_steps = max_steps or m.spec["max_steps"]
        self.r_gold, self.r_step, self.r_gem = cfg.R_GOLD, cfg.R_STEP, cfg.R_GEM
        self.shaping_k = 0.0
        self.shaping_gamma = cfg.GAMMA       # 1.0 = undiscounted compass: standing still earns nothing
        self.rng = random.Random(seed)
        self._starts = None
        self._dist = {"gold": m.d_gold, "exit": m.d_exit}
        self.gx = self.gy = self.gdir = 0                  # the learning guard's body (Phase 3)
        self.reset()

    # ---- what's where right now ---------------------------------------------
    @property
    def world(self) -> World:
        return self.museum.timeline[self.w]

    def guard_pose(self):
        if self.learned_guard:
            return (self.gx, self.gy, self.gdir)
        return self.world.guards[0]

    def all_guards(self):
        g = list(self.world.guards)
        if self.learned_guard:
            g.insert(0, (self.gx, self.gy, self.gdir))
        return g

    @property
    def sphase(self):
        return self.world.lights[0][2] if self.world.lights else 0

    def state(self) -> tuple:
        gx, gy, gd = self.guard_pose()
        return (self.tx, self.ty, gx, gy, gd, self.sphase, int(self.has_gold), self.gems, self.w)

    def guard_cone(self) -> frozenset:
        return self.museum.cone(*self.guard_pose())

    def search_cone(self) -> frozenset:
        return self.world.search_lit

    def lit(self) -> frozenset:
        """Every tile that gets you caught right now."""
        wd = self.world
        if not self.learned_guard:
            return wd.lit
        gx, gy, gd = self.guard_pose()
        return wd.lit | self.museum.cone(gx, gy, gd) | {(gx, gy)}

    def snapshot(self) -> dict:
        """Everything the renderer needs to draw one moment."""
        m = self.museum
        guards = [((x, y), d, m.cone(x, y, d)) for x, y, d in self.all_guards()]
        lights = [(pos, d, m.cone(*pos, d)) for pos, d, _ in self.world.lights]
        return dict(thief=(self.tx, self.ty), thief_dir=self.thief_dir, guards=guards, lights=lights,
                    lasers=dict(self.world.lasers_on), laser_tiles=self.world.laser_tiles,
                    gems=[g for i, g in enumerate(m.gems) if not self.gems >> i & 1],
                    has_gold=self.has_gold, steps=self.steps, done=self.done, outcome=self.outcome,
                    # the first guard / searchlight, for older code
                    guard=guards[0][0], guard_dir=guards[0][1], cone=guards[0][2],
                    search_dir=lights[0][1] if lights else None,
                    scone=self.world.search_lit)

    def seen(self, x=None, y=None) -> bool:
        t = (self.tx, self.ty) if x is None else (x, y)
        return t in self.lit()

    def _who_sees(self):
        t = (self.tx, self.ty)
        wd = self.world
        if self.learned_guard:
            gx, gy, gd = self.guard_pose()
            if t == (gx, gy) or t in self.museum.cone(gx, gy, gd):
                return "guard"
        if t in wd.guard_lit:
            return "guard"
        if t in wd.search_lit:
            return "searchlight"
        if t in wd.laser_tiles:
            return "laser"
        return None

    # ---- potential-based shaping ------------------------------------------
    def potential(self) -> float:
        """Phi(s) = -(walking distance still to go: to the gold, then out).
        Two traps I fell into building this:
          - Phi must NOT be zeroed when the night ends, or getting caught far
            from the gold looks like progress.
          - Phi must measure the WHOLE remaining route, or grabbing the gold
            suddenly puts the exit far away and looks like a step backwards."""
        here = (self.tx, self.ty)
        m = self.museum
        if self.has_gold:
            left = m.d_exit.get(here, 60)
        else:
            left = m.d_gold.get(here, 60) + m.d_exit[m.gold]
        return -self.shaping_k * left

    # ---- reset ------------------------------------------------------------
    def starts(self) -> list:
        """Every way a night can begin. Scripted maps: every tick of the clock.
        A learning guard: anywhere at least 5 steps from the skylight, any facing.
        Minus the ones where the thief is spotted the moment it lands."""
        if self._starts is None:
            m = self.museum
            out = []
            if self.learned_guard:
                cands = [(x, y, d, 0) for (x, y) in m.floor for d in range(4)
                         if m.d_spawn.get((x, y), 0) >= 5 and (x, y) not in (m.gold, m.exit)]
                for st in cands:
                    self.gx, self.gy, self.gdir, self.w = st
                    if not self.seen(*m.spawn):
                        out.append(st)
            else:
                out = [w for w in range(m.L) if m.spawn not in m.timeline[w].lit]
            self._starts = out
        return self._starts

    def reset(self, start=None) -> tuple:
        """Start a new night at a random point of the security cycle."""
        m = self.museum
        self.tx, self.ty = m.spawn
        self.thief_dir = cfg.S
        self.has_gold = False
        self.gems = 0
        self.steps = 0
        self.done = False
        self.outcome = None
        self.w = 0
        if start is None:
            start = self.rng.choice(self.starts())
        if self.learned_guard:
            self.gx, self.gy, self.gdir, _ = start
            self.w = 0
        else:
            self.w = start
        return self.state()

    # ---- one turn ---------------------------------------------------------
    def step(self, thief_a: int, guard_a: int | None = None):
        assert not self.done, "episode is over, call reset()"
        if self.shaping_k:
            phi0 = self.potential()
            s2, r, done, info = self._step(thief_a, guard_a)
            info["shaping"] = self.shaping_gamma * self.potential() - phi0
            return s2, r + info["shaping"], done, info
        return self._step(thief_a, guard_a)

    def _step(self, thief_a: int, guard_a: int | None = None):
        m = self.museum
        r = self.r_step
        info = {"bumped": False, "gold": False, "gem": None, "outcome": None,
                "caught_by": None, "guard_action": guard_a}

        # 1. thief moves (or bumps a wall, or waits)
        if thief_a != cfg.WAIT:
            dx, dy = cfg.ACTION_VEC[thief_a]
            self.thief_dir = cfg.ACTION_TO_DIR[thief_a]
            if m.walkable(self.tx + dx, self.ty + dy):
                self.tx += dx
                self.ty += dy
            else:
                info["bumped"] = True
        here = (self.tx, self.ty)

        # 2. pickups
        if not self.has_gold and here == m.gold:
            self.has_gold = True
            r += self.r_gold
            info["gold"] = True
        for i, gpos in enumerate(m.gems):
            if here == gpos and not self.gems >> i & 1:
                self.gems |= 1 << i
                r += self.r_gem
                info["gem"] = i

        # 3. escape: checked before anyone else moves
        if self.has_gold and here == m.exit:
            return self._end(r + cfg.R_ESCAPE, "escape", info)

        # 4. walked into the light / a laser / the guard
        who = self._who_sees()
        if who:
            info["caught_by"] = who
            return self._end(r + cfg.R_CAUGHT, "caught", info)

        # 5. security moves
        if self.learned_guard:
            if guard_a is None:
                guard_a = self.guard.act(self.state())
            if guard_a == cfg.TURN:
                self.gdir = (self.gdir + 1) % 4
            else:
                dx, dy = cfg.ACTION_VEC[guard_a]
                self.gdir = cfg.ACTION_TO_DIR[guard_a]
                if m.walkable(self.gx + dx, self.gy + dy):
                    self.gx += dx
                    self.gy += dy
        self.w = (self.w + 1) % m.L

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

    def _end(self, r, outcome, info, count_step=True):
        if count_step:
            self.steps += 1
        self.done = True
        self.outcome = outcome
        info["outcome"] = outcome
        return self.state(), r, True, info
