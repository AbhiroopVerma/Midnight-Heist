"""Phase 4: features and the linear brain.   python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as cfg                                   # noqa: E402
from agents.linear import LinearAgent                  # noqa: E402
from env import HeistEnv, Museum                       # noqa: E402
from features import F, HORIZON, NAMES, features, survive   # noqa: E402

GRAND = Museum("grand")


def state(tx, ty, w=0, gold=0, gems=0):
    return (tx, ty, 0, 0, 0, 0, gold, gems, w)


def test_shape_and_bias():
    X = features(GRAND, state(*GRAND.spawn))
    assert X.shape == (5, F) == (5, len(NAMES))
    assert (X[:, NAMES.index("bias")] == 1).all()
    assert X[cfg.WAIT, NAMES.index("wait")] == 1 and X[:4, NAMES.index("wait")].sum() == 0


def test_fatal_matches_the_timeline():
    """'fatal' must be exactly 'that tile is lit now or after security moves'."""
    i = NAMES.index("fatal")
    checked = 0
    for w in range(0, GRAND.L, 7):
        lit = GRAND.timeline[w].lit | GRAND.timeline[(w + 1) % GRAND.L].lit
        for (x, y) in list(GRAND.floor)[::5]:
            if (x, y) in GRAND.timeline[w].lit:
                continue
            X = features(GRAND, state(x, y, w))
            for a, (dx, dy) in enumerate(cfg.ACTION_VEC):
                n = (x + dx, y + dy) if GRAND.walkable(x + dx, y + dy) else (x, y)
                assert X[a, i] == float(n in lit)
                checked += 1
    assert checked > 1000


def test_survive_is_bounded_and_honest():
    for w in range(0, GRAND.L, 11):
        for pos in list(GRAND.floor)[::17]:
            k = survive(GRAND, pos, w)
            assert 0 <= k <= HORIZON


def test_grabbing_a_jewel_counts_as_progress():
    gi = 0
    jx, jy = GRAND.gems[gi]
    for a, (dx, dy) in enumerate(cfg.ACTION_VEC[:4]):
        sx, sy = jx - dx, jy - dy
        if GRAND.walkable(sx, sy):
            X = features(GRAND, state(sx, sy))
            assert X[a, NAMES.index("grab_jewel")] == 1
            assert X[a, NAMES.index("progress")] == 1
            return
    raise AssertionError("no walkable tile next to the jewel")


def test_semi_gradient_step_moves_q_toward_target():
    ag = LinearAgent(GRAND, alpha=0.1, gamma=0.9, seed=0)
    s = state(*GRAND.spawn)
    before = ag.q(s)[cfg.WAIT]
    td = ag.update(s, cfg.WAIT, 1.0, s, None, done=True)
    assert td == 1.0 - before
    assert abs(ag.q(s)[cfg.WAIT] - 1.0) < abs(before - 1.0)


def test_save_load_roundtrip(tmp_path):
    ag = LinearAgent(GRAND, seed=0)
    ag.w = np.arange(F, dtype=float)
    p = tmp_path / "w.npz"
    ag.save(p, trained_on="grand")
    back = LinearAgent.load(p, GRAND)
    assert np.allclose(back.w, ag.w) and str(back.meta["trained_on"]) == "grand"


def test_same_brain_runs_on_every_map():
    ag = LinearAgent(seed=0)
    for name in ("gallery", "atrium", "library", "grand"):
        env = HeistEnv(name)
        ag.bind(env.museum)
        s = env.reset()
        assert ag.q(s).shape == (5,)
