"""Phase 5: scoring, the match, move ratings, and one full night headless.   python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

from match import Match, Night, duel_winner, heist_score, race_winner, record_book, save_night   # noqa: E402


def night(w):
    return Night("escape", "caught", 1, 0, w)


def test_heist_score():
    assert heist_score("caught", 3, 10) == 0
    assert heist_score("timeout", 0, 250) == 0
    assert heist_score("escape", 0, 60) == 1000 - 300
    assert heist_score("escape", 2, 60) == 1000 + 500 - 300
    assert heist_score("escape", 0, 10_000) == 1            # escaping always beats getting caught


def test_winners():
    assert race_winner(700, 635) == "you" and race_winner(0, 635) == "ai" and race_winner(5, 5) == "draw"
    assert duel_winner("thief", "escape") == "you"
    assert duel_winner("thief", "caught") == "ai"
    assert duel_winner("guard", "timeout") == "you"
    assert duel_winner("guard", "escape") == "ai"


def test_best_of_5_stops_at_3():
    m = Match(best_of=5)
    for w in ("you", "ai", "you", "you"):
        assert not m.done
        m.add(night(w))
    assert m.done and m.winner == "you" and (m.you, m.ai) == (3, 1)


def test_draws_dont_count_and_tour_plays_all():
    m = Match(best_of=5)
    for w in ("draw", "draw", "draw", "draw", "ai"):
        m.add(night(w))
    assert m.done and m.winner == "ai"
    t = Match(best_of=5, play_all=True)
    for w in ("you", "you", "you"):
        t.add(night(w))
    assert not t.done                                        # the tour visits every museum
    t.add(night("ai"))
    t.add(night("ai"))
    assert t.done and t.winner == "you"


def test_scores_csv_roundtrip(tmp_path):
    p = str(tmp_path / "scores.csv")
    save_night(p, "race", "grand", "m1", 1, Night("escape", "escape", 900, 800, "you"))
    save_night(p, "race", "grand", "m1", 2, Night("escape", "escape", 1100, 1200, "ai"))
    save_night(p, "guard_vs_thief", "penthouse", "m2", 1, Night("guard", "caught", 0, 0, "you"))
    book = record_book(p)
    assert (book["you"], book["ai"], book["draw"]) == (2, 1, 0)
    assert book["best"] == {"grand": 1100}


def test_move_ratings():
    from play import rate
    q = np.array([8.0, 7.8, 5.0, -10.0, 7.0])
    assert rate(q, 0)[0] == "BEST"
    assert rate(q, 1)[0] == "GOOD"
    assert rate(q, 2)[0] == "RISKY"
    assert rate(q, 3)[0] == "BLUNDER"
    only = np.array([-10.0, -10.0, 6.0, -9.0, -10.0])        # one safe move, and you found it
    assert rate(only, 2)[0] == "BRILLIANT"
    assert abs(rate(q, 2)[1] - (-3.0)) < 1e-9                 # the advantage q(s,a) - max q


def test_one_full_night_headless():
    """Autopilot plays your seat with no randomness on the Gallery: the night
    must finish, get scored, and the match must count it."""
    import play
    args = play.parse(["--map", "gallery", "--autopilot", "0", "--speed", "3", "--no-intro",
                       "--seed", "0", "--mute", "--tile", "24"])
    g = play.Play(args)
    for _ in range(4000):
        g.frame()
        if g.match.nights:
            break
    assert g.match.nights, "the night never ended"
    n = g.match.nights[0]
    assert n.you_outcome == "escape" and n.ai_outcome == "escape"   # same brain, no noise: a dead heat
    assert n.winner == "draw"


def test_holding_a_key_keeps_walking(monkeypatch):
    """No key-repeat events: holding RIGHT must keep the thief moving, step after
    step, and letting go must stop it (no queued overshoot)."""
    import pygame
    import play
    args = play.parse(["--map", "gallery", "--speed", "3", "--no-intro", "--seed", "0", "--mute", "--tile", "24"])
    g = play.Play(args)
    held = {"on": True}

    class Keys:
        def __getitem__(self, k):
            return held["on"] and k == pygame.K_RIGHT

    monkeypatch.setattr(pygame.key, "get_pressed", lambda: Keys())
    g.last_key = pygame.K_RIGHT
    for _ in range(200):
        g.frame()
    moved = g.you.steps
    assert moved >= 5, f"holding RIGHT only made {moved} moves"
    held["on"] = False
    for _ in range(60):
        g.frame()
    assert g.you.steps <= moved + 1                 # at most the move already under way
