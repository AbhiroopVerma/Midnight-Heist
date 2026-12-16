"""
match.py: scoring for Phase 5 (you vs the AI). No pygame, so it's testable.

A night's HEIST SCORE:
    escaped  ->  1000  + 250 per jewel  - 5 per step      (fast and greedy wins)
    busted / out of time  ->  0
Thief vs ghost: the higher score takes the night (equal = draw).
Thief vs guard (or you as the guard): the thief takes the night by escaping, the guard by stopping it.
A match is best of 5: first to 3 nights, or whoever leads after 5 (draws don't count).
"""
from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass, field

ESCAPE_PTS, JEWEL_PTS, STEP_PTS = 1000, 250, 5


def heist_score(outcome: str | None, jewels: int, steps: int) -> int:
    if outcome != "escape":
        return 0
    return max(1, ESCAPE_PTS + JEWEL_PTS * jewels - STEP_PTS * steps)


@dataclass
class Night:
    you_outcome: str
    ai_outcome: str
    you_score: int
    ai_score: int
    winner: str                      # "you" | "ai" | "draw"


def race_winner(you: int, ai: int) -> str:
    return "you" if you > ai else "ai" if ai > you else "draw"


def duel_winner(you_seat: str, thief_outcome: str) -> str:
    """Thief vs guard: escape = the thief's night, anything else = the guard's."""
    thief_won = thief_outcome == "escape"
    return "you" if thief_won == (you_seat == "thief") else "ai"


@dataclass
class Match:
    best_of: int = 5
    play_all: bool = False           # the Heist Tour plays every museum even if it's already decided
    nights: list = field(default_factory=list)

    @property
    def you(self) -> int:
        return sum(n.winner == "you" for n in self.nights)

    @property
    def ai(self) -> int:
        return sum(n.winner == "ai" for n in self.nights)

    @property
    def need(self) -> int:
        return self.best_of // 2 + 1

    @property
    def done(self) -> bool:
        if self.play_all:
            return len(self.nights) >= self.best_of
        return self.you >= self.need or self.ai >= self.need or len(self.nights) >= self.best_of

    @property
    def winner(self) -> str | None:
        if not self.done:
            return None
        return race_winner(self.you, self.ai)

    def add(self, night: Night) -> Night:
        assert not self.done, "match is over"
        self.nights.append(night)
        return night


def save_night(path: str, mode: str, map_name: str, match_id: str, i: int, n: Night):
    """Append one night to logs/scores.csv so you can brag later."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "match", "mode", "map", "night", "you_outcome", "you_score",
                        "ai_outcome", "ai_score", "winner"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), match_id, mode, map_name, i,
                    n.you_outcome, n.you_score, n.ai_outcome, n.ai_score, n.winner])


def record_book(path: str) -> dict:
    """Lifetime totals from scores.csv: nights won / lost / drawn, and your best
    heist score in each museum (races only)."""
    out = {"you": 0, "ai": 0, "draw": 0, "best": {}}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for row in csv.DictReader(f):
            out[row["winner"]] = out.get(row["winner"], 0) + 1
            if row["mode"] == "race":
                m = row["map"]
                out["best"][m] = max(out["best"].get(m, 0), int(row["you_score"]))
    return out
