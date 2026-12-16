"""Run with:  python -m pytest -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg                                   # noqa: E402
from env import HeistEnv, Museum                       # noqa: E402
from agents.tabular import QAgent, RouteEncoder        # noqa: E402

M = Museum()


def fresh(guard=(10, 4, cfg.E), phase=0, thief=None, gold=False):
    """An env with everyone placed by hand."""
    env = HeistEnv(seed=0)
    env.reset(env.starts()[0])
    env.gx, env.gy, env.gdir = guard
    env.sphase = phase
    if thief:
        env.tx, env.ty = thief
    env.has_gold = gold
    return env


def test_cone_lights_corridor():
    assert {(5, 4), (6, 4), (7, 4)} <= M.cone(4, 4, cfg.E)


def test_cone_blocked_by_wall():
    cone = M.cone(10, 4, cfg.S)          # (10,5) is a wall, so nothing below it is lit
    assert (10, 6) not in cone and (10, 5) not in cone


def test_cone_never_behind():
    cone = M.cone(8, 4, cfg.E)
    assert (7, 4) not in cone and (8, 4) not in cone


def test_wall_bump_stays_put():
    env = fresh()
    s, r, done, info = env.step(0)      # up from the skylight is a wall
    assert (env.tx, env.ty) == M.spawn and info["bumped"]


def test_exit_locked_without_gold():
    env = fresh(thief=(17, 1))
    s, r, done, info = env.step(3)
    assert (env.tx, env.ty) == M.exit and not done


def test_gold_pickup_once():
    env = fresh(thief=(15, 11), phase=0)    # searchlight faces North
    s, r, done, info = env.step(3)
    assert info["gold"] and env.has_gold and r > 1.0
    env.step(2)
    s, r, done, info = env.step(3)
    assert not info["gold"] and r < 0


def test_escape():
    env = fresh(thief=(17, 1), gold=True)
    s, r, done, info = env.step(3)
    assert done and info["outcome"] == "escape" and r > 9


def test_walking_into_guard_is_caught():
    env = fresh(guard=(10, 4, cfg.W), thief=(11, 4))   # guard facing away
    s, r, done, info = env.step(2)
    assert done and info["outcome"] == "caught" and info["caught_by"] == "guard"


def test_searchlight_catches():
    env = fresh(thief=(15, 10), phase=2 * cfg.MAPS['gallery']['hold'])  # facing South
    s, r, done, info = env.step(3)                         # step into its light
    assert done and info["caught_by"] == "searchlight"


def test_patrol_and_searchlight_in_lockstep():
    env = HeistEnv()
    assert len(env.guard.route) == 36
    assert len(env.guard.route) % env.search.period == 0


def test_compass_does_not_punish_gold():
    env = fresh(thief=(15, 11), phase=0)
    env.shaping_k = 0.3
    s, r, done, info = env.step(3)
    assert info["gold"] and info["shaping"] > 0


def test_terminal_update_does_not_bootstrap():
    env = HeistEnv()
    agent = QAgent(RouteEncoder(env), alpha=1.0, gamma=0.99, seed=0)
    s = env.reset(env.starts()[0])
    s2 = (2, 1) + s[2:]
    agent.Q[agent.enc(s2)] = 100.0       # a huge value that must be ignored
    agent.update(s, 3, -10.0, s2, 0, done=True)
    assert np.isclose(agent.q(s)[3], -10.0)


def test_every_map_parses_and_patrols_legally():
    for name in cfg.MAPS:
        env = HeistEnv(name)          # asserts: patrol never walks through a wall, lockstep holds
        assert env.starts(), name


def test_arena_guard_takes_orders():
    from agents.tabular import FullEncoder
    env = HeistEnv("penthouse", seed=0)
    s = env.reset(env.starts()[0])
    g0 = (env.gx, env.gy, env.gdir)
    env.step(cfg.WAIT, cfg.TURN)       # the learning guard turns because WE said so
    assert (env.gx, env.gy) == g0[:2] and env.gdir == (g0[2] + 1) % 4
    assert len(FullEncoder(env).shape) == 6
