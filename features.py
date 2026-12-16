"""
features.py: Phase 4. Describe (state, action) with a handful of numbers.

A Q-table remembers every (tile, clock, gold, jewels) combination separately:
12 million entries on the Grand Museum. Instead we describe each possible move
with 14 numbers that mean the same thing on ANY map ("does this move get me
caught?", "does it bring me closer to the goal?") and learn one weight per number:

    q(s, a) = w . x(s, a)                 (Sutton & Barto, Ch 9-10)

Because the features don't mention coordinates, the same 14 weights work on a
museum the thief has never seen.

The security is scripted, so "will this tile be lit next turn?" is just a
lookup in the map's timeline: the thief's eyes, not a cheat. It can see the
guard's torch coming.
"""
from __future__ import annotations

import numpy as np

import config as cfg

NAMES = [
    "bias",            # always 1
    "fatal",           # this move gets me caught this turn
    "lit_soon",        # if I stay on that tile next turn, I'm caught
    "doomed",          # from that tile, how few turns I could survive (6-step lookahead)
    "near_light",      # that tile is right next to light
    "progress",        # +1 closer to the goal (gold, then exit), -1 further
    "distance",        # how far that tile is from the goal (0..1)
    "progress_gold",   # progress, but only counts once I'm carrying the gold
    "grab_gold",       # this move picks up the gold
    "escape",          # this move walks out with the gold
    "jewel_progress",  # +1 closer to a bonus jewel, if one is within JEWEL_REACH steps
    "grab_jewel",      # this move picks up a jewel
    "guard_close",     # how close the nearest guard will be (0..1)
    "wait",            # this move is WAIT
]
F = len(NAMES)
MOVES = cfg.ACTION_VEC          # up, down, left, right, wait


HORIZON = 6
JEWEL_REACH = 8          # a jewel further than this isn't worth the detour, so don't even look
JEWEL_BONUS = 6          # a jewel is worth a detour of up to this many extra steps


def survive(m, pos, t, k=HORIZON):
    """How many more turns (up to k) can a thief standing safely on `pos` at clock t
    stay alive, whatever it does? Memoised per map. This is the thief 'reading' the
    security schedule a few moves ahead, like you would."""
    cache = m.__dict__.setdefault("_survive", {})
    key = (pos, t, k)
    if key in cache:
        return cache[key]
    best = 0
    if k > 0:
        L = m.L
        lit_a, lit_b = m.timeline[t].lit, m.timeline[(t + 1) % L].lit
        for dx, dy in MOVES:
            n = (pos[0] + dx, pos[1] + dy)
            if not m.walkable(*n):
                n = pos
            if n in lit_a or n in lit_b:
                continue
            best = max(best, 1 + survive(m, n, (t + 1) % L, k - 1))
            if best == k:
                break
    cache[key] = best
    return best


def _target_dist(m, pos, gold, left=()):
    """Steps still to walk: to the gold, then out. If a jewel is close and the
    detour is cheap, the route goes via the jewel (counted JEWEL_BONUS steps cheaper).
    Without this the thief can't learn detours at all (see README, Phase 4)."""
    if gold:
        best = m.d_exit.get(pos, 99)
    else:
        best = m.d_gold.get(pos, 99) + m.d_exit[m.gold]
    for i in left:
        dj = m.d_gems[i].get(pos, 99)
        if dj <= JEWEL_REACH:
            g = m.gems[i]
            rest = m.d_exit[g] if gold else m.d_gold[g] + m.d_exit[m.gold]
            best = min(best, dj + rest - JEWEL_BONUS)
    return best


def features(m, s) -> np.ndarray:
    """x(s, a) for all 5 actions -> array of shape (5, F). m is a Museum."""
    tx, ty, gold, gems, w = s[0], s[1], s[6], s[7], s[8]
    L = m.L
    T1 = m.timeline[w].lit                      # caught after my move, before security moves
    T2 = m.timeline[(w + 1) % L].lit            # caught after security moves
    T3 = m.timeline[(w + 2) % L].lit            # ...and if I stand still one more turn
    guards_next = m.timeline[(w + 1) % L].guards
    dmax = max(1, m.d_gold.get(m.spawn, 50) + m.d_exit[m.gold])
    here = (tx, ty)
    left = [i for i in range(len(m.gems)) if not gems >> i & 1]
    d_here = _target_dist(m, here, gold, left)
    jd_here = min((m.d_gems[i].get(here, 99) for i in left), default=0)

    X = np.zeros((5, F), dtype=np.float64)
    X[:, 0] = 1.0
    for a, (dx, dy) in enumerate(MOVES):
        n = (tx + dx, ty + dy)
        if not m.walkable(*n):
            n = here
        escape = gold and n == m.exit
        X[a, 1] = float((n in T1 or n in T2) and not escape)
        X[a, 2] = float(n in T3)
        if not X[a, 1] and not escape:                         # look a few moves ahead
            X[a, 3] = 1 - survive(m, n, (w + 1) % L) / HORIZON
        X[a, 4] = float(any((n[0] + ex, n[1] + ey) in T2 for ex, ey in cfg.DIR_VEC))
        jewel_here = [i for i in left if m.gems[i] == n]
        d_n = _target_dist(m, n, gold or n == m.gold, [i for i in left if i not in jewel_here])
        prog = 1.0 if (n == m.gold and not gold) or jewel_here else float(np.sign(d_here - d_n))
        X[a, 5] = prog
        X[a, 6] = min(1.0, d_n / dmax)
        X[a, 7] = prog * gold
        X[a, 8] = float(n == m.gold and not gold)
        X[a, 9] = float(escape)
        if left:
            jd_n = min(m.d_gems[i].get(n, 99) for i in left)
            if jd_here <= JEWEL_REACH:
                X[a, 10] = float(np.sign(jd_here - jd_n))
            X[a, 11] = float(any(n == m.gems[i] for i in left))
        if guards_next:
            dg = min(abs(n[0] - gx) + abs(n[1] - gy) for gx, gy, _ in guards_next)
            X[a, 12] = max(0.0, 1 - dg / 6)
        X[a, 13] = float(a == cfg.WAIT)
    return X
