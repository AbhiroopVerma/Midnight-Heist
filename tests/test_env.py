"""Run with:  python -m pytest -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg                                   # noqa: E402
from env import HeistEnv, Museum                       # noqa: E402
from guards import PatrolGuard                         # noqa: E402
from agents.tabular import QAgent                      # noqa: E402

M = Museum()


def test_cone_lights_corridor():
    cone = M.cone(1, 3, cfg.E)
    assert {(2, 3), (3, 3), (4, 3)} <= cone


def test_cone_blocked_by_wall():
    # guard at (4,3) looking South: the wall at (4,4) hides the gold at (4,5)
    cone = M.cone(4, 3, cfg.S)
    assert (4, 5) not in cone
    assert (4, 4) not in cone           # walls are never "lit floor"


def test_cone_never_behind():
    cone = M.cone(5, 3, cfg.E)
    assert (4, 3) not in cone and (5, 3) not in cone


def test_wall_bump_stays_put():
    env = HeistEnv(guard=PatrolGuard(), seed=0)
    env.reset(guard_start=(8, 3, cfg.S))
    s, r, done, info = env.step(0)      # up from (1,1) is a wall
    assert (env.tx, env.ty) == (1, 1) and info["bumped"]


def test_exit_locked_without_gold():
    env = HeistEnv(guard=PatrolGuard(), seed=0)
    env.reset(guard_start=(8, 3, cfg.W))
    env.tx, env.ty = 7, 8
    s, r, done, info = env.step(3)      # right, onto E, but no gold
    assert (env.tx, env.ty) == (8, 8) and not done


def test_gold_pickup_once():
    env = HeistEnv(guard=PatrolGuard(), seed=0)
    env.reset(guard_start=(8, 3, cfg.S))
    env.tx, env.ty = 3, 5
    s, r, done, info = env.step(3)      # right, onto the gold
    assert info["gold"] and env.has_gold and r > 1.0
    s, r, done, info = env.step(2)      # step off
    s, r, done, info = env.step(3)      # step back on: no second reward
    assert not info["gold"] and r < 0


def test_escape():
    env = HeistEnv(guard=PatrolGuard(), seed=0)
    env.reset(guard_start=(1, 3, cfg.E))
    env.tx, env.ty, env.has_gold = 7, 8, True
    s, r, done, info = env.step(3)
    assert done and info["outcome"] == "escape" and r > 9


def test_walking_into_guard_is_caught():
    env = HeistEnv(guard=PatrolGuard(), seed=0)
    env.reset(guard_start=(4, 3, cfg.W))
    env.tx, env.ty = 4, 2               # guard is directly below, facing away
    s, r, done, info = env.step(1)      # walk down into him
    assert done and info["outcome"] == "caught"


def test_patrol_loop_is_18_steps():
    assert len(PatrolGuard().route) == 18


def test_terminal_update_does_not_bootstrap():
    agent = QAgent(alpha=1.0, gamma=0.99, seed=0)
    s = (1, 1, 1, 3, cfg.E, 0)
    s2 = (2, 1, 2, 3, cfg.E, 0)
    agent.Q[s2] = 100.0                 # a huge value that must be ignored
    agent.update(s, 3, -10.0, s2, 0, done=True)
    assert np.isclose(agent.Q[s + (3,)], -10.0)
