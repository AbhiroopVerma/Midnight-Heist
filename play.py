"""
play.py: Phase 5. YOU vs THE AI.

    python play.py                    # HEIST TOUR: 5 nights, 5 museums, you vs the AI
    python play.py --map grand        # best of 5 in one museum, racing the AI's ghost
    python play.py --map penthouse    # you're the thief, the guard LEARNED to hunt (Phase 3)
    python play.py --as guard         # you're the guard; the trained thief tries to rob you

Racing the ghost: same night, same security. Every key you press, the AI's thief
moves too. Heist score = 1000 for escaping + 250 per jewel - 5 per step (busted = 0).
On the Penthouse it's a straight duel: the thief wins by escaping, the guard by stopping it.

The AI rates every move you make with its own Q-values (chess.com style):
    BRILLIANT  the only move that keeps you alive, and you found it
    BEST       exactly what the AI would do
    GOOD       close enough (less than 0.5 worse)
    RISKY      the AI thinks you gave away some value
    BLUNDER    the AI thinks that move gets you caught

Keys: ARROWS/WASD move | SPACE wait (thief) or turn (guard) | C danger preview (easy mode)
      Q coach (the AI's Q-values for YOUR spot) | L lit tiles | H P overlays | 1 2 3 speed
      N new match | M mute | ESC quit
"""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(argv=None):
    p = argparse.ArgumentParser(description="Midnight Heist: you vs the AI")
    p.add_argument("--as", dest="seat", default="thief", choices=["thief", "guard"])
    p.add_argument("--map", default=None, help="one museum for all 5 nights (default: the Heist Tour)")
    p.add_argument("--best-of", type=int, default=5)
    p.add_argument("--easy", action="store_true", help="start with the danger preview (C) on")
    p.add_argument("--coach", action="store_true", help="start with the coach (Q) on")
    p.add_argument("--speed", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tile", type=int, default=None)
    p.add_argument("--mute", action="store_true")
    p.add_argument("--no-intro", action="store_true")
    p.add_argument("--overlays", default="L")
    # recording / demos
    p.add_argument("--headless", action="store_true")
    p.add_argument("--record", default=None)
    p.add_argument("--autopilot", type=float, default=None, metavar="EPS",
                   help="DEMO: your seat is played by the AI's brain, making a random move EPS of the time")
    p.add_argument("--matches", type=int, default=0, help="quit after this many matches (0 = never)")
    p.add_argument("--web", action="store_true", help="browser build: one fixed canvas, async loop")
    return p.parse_args(argv)


ARGS = parse() if __name__ == "__main__" else None
if ARGS and ARGS.headless:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np          # noqa: E402
import pygame               # noqa: E402

import config as cfg        # noqa: E402
import fx                   # noqa: E402
from agents.linear import LinearAgent   # noqa: E402
from agents.tabular import QAgent       # noqa: E402
from env import HeistEnv, Museum        # noqa: E402
from match import Match, Night, duel_winner, heist_score, race_winner, record_book, save_night   # noqa: E402
import render                           # noqa: E402
from render import Renderer             # noqa: E402
from sounds import Sfx                  # noqa: E402

C = cfg.C
CK = os.path.join(HERE, "checkpoints")
SCORES = os.path.join(HERE, "logs", "scores.csv")
AI_PINK = (255, 110, 180)
SHORT = {"gallery": "GALLERY", "atrium": "ATRIUM", "library": "LIBRARY", "grand": "GRAND", "penthouse": "PENTHOUSE"}
TOUR = [("gallery", "race"), ("atrium", "race"), ("library", "race"), ("grand", "race"), ("penthouse", "duel_thief")]
STEP_FRAMES = {1: 11, 2: 7, 3: 3}          # your moves: snappy, not cinematic
AI_FRAMES = {1: 7, 2: 4, 3: 2}             # the AI finishing alone
KEYMAP = {pygame.K_UP: 0, pygame.K_w: 0, pygame.K_DOWN: 1, pygame.K_s: 1, pygame.K_LEFT: 2, pygame.K_a: 2,
          pygame.K_RIGHT: 3, pygame.K_d: 3, pygame.K_SPACE: 4}     # same order as cfg.THIEF_ACTION_NAMES
WEB_CANVAS = (1600, 900)


def web_tile(museum):
    """Biggest tile that fits the museum + sidebar inside the web canvas."""
    w, h = WEB_CANVAS
    return int(max(28, min(88, (w - cfg.SIDEBAR) // museum.w, (h - 10) // museum.h)))


RATING_COL = {"BRILLIANT": (80, 220, 255), "BEST": (90, 230, 150), "GOOD": (170, 220, 150),
              "RISKY": (255, 180, 70), "BLUNDER": (255, 70, 90)}


# --------------------------------------------------------------------------
# Brains
# --------------------------------------------------------------------------
def thief_brain(map_name, museum, probe):
    """The AI thief for a museum: its Q-table if it has one, else the Phase 4 linear brain."""
    q = os.path.join(CK, f"{map_name}_thief_q_final.npz")
    if os.path.exists(q):
        return QAgent.load(q, probe), "Q-TABLE"
    for name in (map_name, "universal"):
        p = os.path.join(CK, f"{name}_thief_linear.npz")
        if os.path.exists(p):
            return LinearAgent.load(p, museum), "LINEAR BRAIN"
    sys.exit(f"No AI brain for {map_name}. Run `python train.py --map {map_name}` or `python phase4.py`.")


def arena_brains(probe):
    """Phase 3's final league thief and guard (trained against everything that came before)."""
    rounds = sorted(f for f in os.listdir(CK) if f.startswith("penthouse_league_thief_r"))
    if not rounds:
        sys.exit("The Penthouse needs Phase 3 brains. Run `python arena.py` first (about 5 minutes).")
    r = rounds[-1][-6:-4]
    thief = QAgent.load(os.path.join(CK, f"penthouse_league_thief_r{r}.npz"), probe)
    guard = QAgent.load(os.path.join(CK, f"penthouse_league_guard_r{r}.npz"), probe)
    return thief, guard, int(r)


def rate(q, a):
    """Grade a move with the AI's Q-values: how much value did it give away?"""
    q = np.asarray(q, dtype=float)
    best = float(q.max())
    adv = float(q[a]) - best                       # the advantage A(s, a) = q(s, a) - max q(s, .)
    if adv >= -1e-6:
        second = np.sort(q)[-2] if len(q) > 1 else best
        if best - second > 4 and best > 0:
            return "BRILLIANT", adv
        return "BEST", adv
    if adv > -0.5:
        return "GOOD", adv
    if q[a] < -4 and best > -4:
        return "BLUNDER", adv
    return "RISKY", adv


# --------------------------------------------------------------------------
# The game
# --------------------------------------------------------------------------
class Play:
    def __init__(self, args):
        self.args = args
        self.rng = random.Random(args.seed if args.seed is not None else time.time_ns())
        self.auto_rng = random.Random(self.rng.random())        # autopilot noise, separate from the particles
        self.sfx = Sfx(enabled=not args.mute and not args.headless, log=bool(args.record))
        self.speed = args.speed
        if args.seat == "guard":
            self.plan = [("penthouse", "duel_guard")] * args.best_of
            self.mode_name = "YOU ARE THE GUARD"
        elif args.map:
            kind = "duel_thief" if args.map == "penthouse" else "race"
            self.plan = [(args.map, kind)] * args.best_of
            self.mode_name = f"BEST OF {args.best_of}  ·  {cfg.MAPS[args.map]['title']}"
        else:
            self.plan = TOUR[:args.best_of]
            self.mode_name = "HEIST TOUR  ·  5 MUSEUMS"
        self.tour = not args.map and args.seat == "thief"
        self.overlays = set(args.overlays.upper()) | ({"C"} if args.easy else set())
        self.coach_on = args.coach
        self.r = None
        self.cur_map = None
        self.museums = {}
        self.recorder = None
        self.matches = 0
        self.quit = False
        if args.web:
            pygame.init()
            self.display = pygame.display.set_mode(WEB_CANVAS)
            pygame.display.set_caption("Midnight Heist")
        self.new_match(first=True)

    # ---- matches and nights -----------------------------------------------------
    def new_match(self, first=False):
        self.match = Match(best_of=len(self.plan), play_all=self.tour)
        self.match_id = time.strftime("%Y%m%d_%H%M%S")
        self.night_i = 0
        self.lifetime = record_book(SCORES)
        self.load_night()
        self.phase = "intro" if first and not self.args.no_intro else "fadein"
        self.age = 0

    def load_night(self):
        map_name, kind = self.plan[self.night_i]
        self.kind = kind
        if map_name not in self.museums:
            self.museums[map_name] = Museum(map_name)
        m = self.museums[map_name]
        self.probe = HeistEnv(map_name, museum=m)
        if map_name != self.cur_map:
            overlays = self.r.overlays if self.r else self.overlays
            if self.args.web:
                self.r = Renderer(m, title_sub=self.mode_name, tile=web_tile(m), offscreen=True)
            else:
                self.r = Renderer(m, title_sub=self.mode_name, tile=self.args.tile)
            self.r.overlays = set(overlays)
            self.r.race_sub = "YOU: {o} ON STEP {s}"
            self.cur_map = map_name
            if self.args.record and self.recorder is None:
                from recorder import Recorder       # not in the browser: it needs ffmpeg
                self.recorder = Recorder(self.args.record, (1920, 1080))
        self.map_name, self.museum = map_name, m

        # who plays what tonight
        self.ai_thief = self.ai_guard = self.coach = None
        if kind == "race":
            self.ai_thief, self.ai_kind = thief_brain(map_name, m, self.probe)
            self.coach = self.ai_thief
            self.opponent = "THE AI'S GHOST"
        else:
            thief, guard, gen = arena_brains(self.probe)
            if kind == "duel_thief":
                self.ai_guard, self.coach = guard, thief
                self.opponent = "THE LEARNED GUARD"
            else:
                self.ai_thief, self.coach = thief, guard
                self.opponent = "THE LEAGUE THIEF"
        self.r.set_brain(self.coach.q if kind != "duel_guard" else None, None, [], None)

        start = self.rng.choice(self.probe.starts())
        self.envs = []
        n = 2 if kind == "race" else 1
        for _ in range(n):
            env = HeistEnv(map_name, museum=m)
            env.reset(start)
            self.envs.append(env)
        self.you = self.envs[-1]
        labels = ["AI", "YOU"] if kind == "race" else (["YOU"] if kind == "duel_thief" else ["AI THIEF"])
        tints = [AI_PINK, None] if kind == "race" else ([None] if kind == "duel_thief" else [AI_PINK])
        alphas = [175, 255] if kind == "race" else [255]
        self.r.new_episode([m.spawn] * n, labels, tints, alphas, snap=self.you.snapshot())
        self.ret = 0.0
        self.queue = []
        self.tween = 0
        self.stepped = False
        self.waiting = False
        self.ratings = []
        self.last_rating = None
        self.auto_wait = 0
        self.night_done = False
        self.held = False

    # ---- the AI's view of your position -------------------------------------------
    def coach_q(self):
        s = self.you.state()
        return np.asarray(self.coach.q(s), dtype=float)

    def preview(self):
        """Easy mode: every tile that could be lit after your next move."""
        env, m = self.you, self.museum
        if env.done:
            return set()
        if self.kind == "race":
            return set(m.timeline[(env.w + 1) % m.L].lit)
        if self.kind == "duel_thief":            # the guard could go 5 ways: show all of them
            out = set()
            for a in range(5):
                gx, gy, gd = env.gx, env.gy, env.gdir
                if a == cfg.TURN:
                    gd = (gd + 1) % 4
                else:
                    dx, dy = cfg.ACTION_VEC[a]
                    gd = cfg.ACTION_TO_DIR[a]
                    if m.walkable(gx + dx, gy + dy):
                        gx, gy = gx + dx, gy + dy
                out |= set(m.cone(gx, gy, gd)) | {(gx, gy)}
            return out
        # you're the guard: where the thief could step next
        x, y = env.tx, env.ty
        return {(x + dx, y + dy) for dx, dy in cfg.DIR_VEC if m.walkable(x + dx, y + dy)}

    # ---- one turn ------------------------------------------------------------------
    def take_step(self, your_a):
        prevs, news, infos = [], [], []
        guard_new = None
        for env in self.envs:
            if env.done:
                prevs.append(None)
                news.append(None)
                infos.append({})
                continue
            s = env.state()
            mine = env is self.you
            ga = None
            if self.kind == "race":
                a = your_a if mine else self.ai_thief.act(s, greedy=True)
            elif self.kind == "duel_thief":
                a, ga = your_a, self.ai_guard.act(s, greedy=True)
            else:
                a, ga = self.ai_thief.act(s, greedy=True), your_a
            if mine and your_a is not None:
                q = self.coach_q()
                grade, adv = rate(q, your_a)
                self.ratings.append(grade)
                self.last_rating = (grade, adv, int(np.argmax(q)))
            p = env.snapshot()
            _, rwd, done, info = env.step(a, ga)
            n = env.snapshot()
            prevs.append(p)
            news.append(n)
            infos.append(info)
            if not done or guard_new is None:
                guard_new = n
            if mine:
                self.ret += rwd
                self._sounds(info, p, n)
        self.r.start_step(prevs, news, infos, guard_new)
        if your_a is not None and self.last_rating:
            grade = self.last_rating[0]
            if self.kind == "duel_guard":
                g = self.r.guards[0]
                x, y = g.p1
            else:
                x, y = self.r.thieves[-1].p1
            if grade in ("BRILLIANT", "BLUNDER", "RISKY") and not self.you.done:
                k = render.K
                self.r.fx.float_text(grade, x, y - 62 * k, RATING_COL[grade], size=max(14, int(22 * k)), kind="ui_bold")

    def _sounds(self, info, p, n):
        sf = self.sfx
        if info.get("outcome") == "caught":
            sf.play("busted" if self.kind != "duel_guard" else "win", 0.8)
        elif info.get("outcome") == "escape":
            sf.play("escape" if self.kind != "duel_guard" else "lose", 0.8)
        elif info.get("gold"):
            sf.play("gold", 0.8)
        elif info.get("gem") is not None:
            sf.play("jewel", 0.8)
        elif info.get("bumped"):
            sf.play("bump", 0.5)
        else:
            sf.play("step" if self.kind != "duel_guard" else "turn", 0.4)
        if any(on and not p["lasers"].get(g) for g, on in n["lasers"].items()):
            sf.play("laser", 0.35)

    # ---- night over: score it --------------------------------------------------------
    def score_night(self):
        if self.kind == "race":
            ai, you = self.envs
            ys = heist_score(you.outcome, bin(you.gems).count("1"), you.steps)
            as_ = heist_score(ai.outcome, bin(ai.gems).count("1"), ai.steps)
            night = Night(you.outcome, ai.outcome, ys, as_, race_winner(ys, as_))
        else:
            env = self.you
            ts = heist_score(env.outcome, bin(env.gems).count("1"), env.steps)
            seat = "thief" if self.kind == "duel_thief" else "guard"
            w = duel_winner(seat, env.outcome)
            if seat == "thief":
                night = Night(env.outcome, "guard", ts, 0, w)
            else:
                night = Night("guard", env.outcome, 0, ts, w)
        self.match.add(night)
        mode = {"race": "race", "duel_thief": "thief_vs_guard", "duel_guard": "guard_vs_thief"}[self.kind]
        if self.args.autopilot is None:              # only real games go in the record book
            save_night(SCORES, mode, self.map_name, self.match_id, len(self.match.nights), night)
        word, col = {"you": ("YOU TAKE IT", C["thief"]), "ai": ("AI TAKES IT", AI_PINK),
                     "draw": ("DEAD HEAT", C["meh"])}[night.winner]
        if self.kind == "race":
            sub = f"YOU {night.you_score:,}  ·  AI {night.ai_score:,}"
        elif self.kind == "duel_thief":
            sub = {"escape": "YOU GOT OUT", "caught": "THE GUARD GOT YOU", "timeout": "THE SUN CAME UP"}[self.you.outcome]
        else:
            sub = {"escape": "IT GOT AWAY", "caught": "YOU CAUGHT IT", "timeout": "IT RAN OUT OF NIGHT"}[self.you.outcome]
        acc = self.accuracy()
        if acc:
            sub += f"  ·  {acc[0]}% LIKE THE AI"
        self.r.fx.stamp = fx.Stamp(word, sub, col, angle=-4)
        self.sfx.play("win" if night.winner == "you" else "lose" if night.winner == "ai" else "turn", 0.6)
        return night

    def accuracy(self):
        n = len(self.ratings)
        if not n:
            return None
        good = sum(g in ("BRILLIANT", "BEST") for g in self.ratings)
        blunders = sum(g == "BLUNDER" for g in self.ratings)
        return round(100 * good / n), good, n, blunders

    # ---- the sidebar --------------------------------------------------------------
    def status(self):
        th = self.r.thieves[-1]
        env = self.you
        if self.kind == "duel_guard":
            if th.outcome == "caught":
                return "YOU CAUGHT IT", C["good"]
            if th.outcome == "escape":
                return "IT GOT AWAY", C["bad"]
            if th.outcome == "timeout":
                return "IT RAN OUT OF NIGHT", C["good"]
            if env.has_gold:
                return "IT HAS THE GOLD!", C["danger"]
            return "HUNTING", C["cone"]
        if th.outcome == "caught":
            return "BUSTED", C["bad"]
        if th.outcome == "escape":
            return "ESCAPED", C["good"]
        if th.outcome == "timeout":
            return "OUT OF TIME", C["meh"]
        if self.r.danger:
            return "EXPOSED", C["danger"]
        if env.has_gold:
            return "CARRYING THE GOLD", C["gold"]
        return "SNEAKING", C["thief"]

    def hud(self):
        env = self.you
        title = cfg.MAPS[self.map_name]["title"]
        badge = []
        if self.args.autopilot is not None:
            badge.append(f"AUTOPILOT DEMO (AI + {self.args.autopilot:.0%} RANDOM)")
        elif self.waiting and (self.r.frame // 22) % 2 == 0:
            badge.append("YOUR MOVE")
        if self.recorder:
            badge.append("REC   ")
        if getattr(self, "show_fps", False):
            ts = getattr(self, "_fps_t", [])[-30:]
            fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0
            badge.append(f"{fps:.0f} FPS  ·  {self.r.frame} TICKS")
        h = {"episode": self.night_i + 1, "step": env.steps, "max_steps": env.max_steps,
             "status": self.status(), "ret": -self.ret if self.kind == "duel_guard" else self.ret,
             "state": env.state(),
             "badge": "  ".join(badge), "compact": self.r.H < 1000,
             "night_title": f"NIGHT {self.night_i + 1} OF {len(self.plan)}",
             "night_sub": f"{title}  ·  VS {self.opponent}"}
        # who's on the board
        if self.kind == "race":
            ai, you = self.envs
            h["ghosts"] = [("YOU", C["thief"], you.outcome if self.r.thieves[1].outcome else None),
                           ("THE AI'S GHOST", AI_PINK, ai.outcome if self.r.thieves[0].outcome else None)]
            h["ghost_title"] = "THE RACE  ·  SAME NIGHT, SAME SECURITY"
            h["blurb"] = [f"Every key you press, the AI ({self.ai_kind.lower()}) moves too.",
                          "Escape 1000 + jewels 250 each - 5 per step."]
        else:
            you_thief = self.kind == "duel_thief"
            h["ghosts"] = [("YOU (THIEF)" if you_thief else "THE AI THIEF", C["thief"] if you_thief else AI_PINK,
                            env.outcome if self.r.thieves[0].outcome else None)]
            h["ghost_title"] = "THE DUEL  ·  " + ("YOU vs A GUARD THAT LEARNED" if you_thief else "YOU ARE THE GUARD")
            h["blurb"] = (["The guard trained 120k nights against thieves.", "It reacts to where YOU are."] if you_thief else
                          ["Arrows move (you face where you walk).", "SPACE turns 90°. Catch it before it escapes."])
            if not you_thief:
                h["guard_label"] = "YOU"
                h["guard_mode"] = "YOU"
        h["ghost_pad"] = 0
        # the AI grades you
        if self.last_rating:
            grade, adv, best = self.last_rating
            names = cfg.THIEF_ACTION_NAMES if self.kind != "duel_guard" else ["NORTH", "SOUTH", "WEST", "EAST", "TURN"]
            detail = "the AI agrees" if grade in ("BEST", "BRILLIANT") else f"{adv:+.1f}  ·  AI wanted {names[best]}"
            h["rating"] = (grade, RATING_COL[grade], detail)
            acc = self.accuracy()
            if acc:
                h["accuracy"] = f"MATCHED THE AI ON {acc[1]} OF {acc[2]} MOVES ({acc[0]}%)  ·  {acc[3]} BLUNDER{'S' if acc[3] != 1 else ''}"
        # coach
        if self.coach_on and not env.done:
            q = self.coach_q()
            if self.kind == "duel_guard":
                h["guard_q"], h["guard_action"] = q, int(np.argmax(q))
                h["gq_title"] = "COACH  ·  WHAT THE AI GUARD WOULD DO HERE"
            else:
                h["coach"] = True
                h["q"], h["action"] = q, int(np.argmax(q))
                h["q_title"] = "COACH  ·  WHAT THE AI WOULD DO HERE"
        if "C" in self.r.overlays:
            h["preview"] = self.preview()
        # the match
        lt = self.lifetime
        h["match"] = {"you": self.match.you, "ai": self.match.ai, "best_of": len(self.plan),
                      "nights": [n.winner for n in self.match.nights], "current": self.night_i,
                      "title": ("HEIST TOUR  ·  5 MUSEUMS" if self.tour else f"THE MATCH  ·  BEST OF {len(self.plan)}"),
                      "labels": [SHORT.get(mp, mp.upper()) for mp, _ in self.plan] if self.tour else None,
                      "line": f"ALL TIME: YOU {lt['you']}  ·  AI {lt['ai']}  ·  DRAWS {lt['draw']}",
                      "line2": (f"YOUR BEST HEIST HERE: {lt['best'][self.map_name]:,}" if lt["best"].get(self.map_name) else None)}
        move = "turn" if self.kind == "duel_guard" else "wait"
        h["keys"] = [("ARROWS", "move"), ("SPACE", move), ("C", "danger"), ("Q", "coach"), ("L", "light"),
                     ("1-3", "speed"), ("N", "rematch"), ("ESC", "quit")]
        h["keys_on"] = {"Q"} if self.coach_on else set()
        return h

    # ---- input ------------------------------------------------------------------
    def handle(self, ev):
        if ev.type == pygame.QUIT:
            return False
        if ev.type != pygame.KEYDOWN:
            return True
        k = ev.key
        self.last_key_name = pygame.key.name(k)
        if k == pygame.K_ESCAPE:
            return self.args.web                     # nothing to quit to in a browser tab
        if self.phase == "intro":
            self.phase, self.age = "fadein", 0
            return True
        if k in KEYMAP and self.args.autopilot is None:
            self.last_key = k
            if self.phase in ("play", "fadein") and not self.you.done:
                self.queue = [KEYMAP[k]]                   # a tap = exactly one move, even mid-animation
            elif self.phase == "matchover":
                self.new_match()
            return True
        if k == pygame.K_c:
            self.r.overlays ^= {"C"}
        elif k == pygame.K_q:
            self.coach_on = not self.coach_on
        elif k in (pygame.K_l, pygame.K_h, pygame.K_p) and self.kind != "duel_guard":
            self.r.overlays ^= {pygame.key.name(k).upper()}
        elif k == pygame.K_l:
            self.r.overlays ^= {"L"}
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
            self.speed = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3}[k]
        elif k == pygame.K_m:
            self.sfx.ok = not self.sfx.ok and bool(self.sfx.sounds)
        elif k == pygame.K_n:
            self.new_match()
        elif k == pygame.K_f:
            self.show_fps = not getattr(self, "show_fps", False)
        return True

    def held_move(self):
        """Hold a key to keep walking: once a move finishes, whatever is still held
        is the next move (the key pressed last wins if you hold two)."""
        keys = pygame.key.get_pressed()
        last = getattr(self, "last_key", None)
        if last is not None and keys[last]:
            return KEYMAP[last]
        for k, a in KEYMAP.items():
            if keys[k]:
                return a
        return None

    def autopilot_move(self):
        """DEMO only: the AI's own brain plays your seat, with some random moves."""
        self.auto_wait += 1
        if self.auto_wait < 4:
            return None
        self.auto_wait = 0
        if self.auto_rng.random() < self.args.autopilot:
            return self.auto_rng.randrange(5)
        return int(np.argmax(self.coach_q()))

    # ---- one frame ----------------------------------------------------------------
    def frame(self, draw=True):
        """One game tick (1/60 s). draw=False runs the logic only: the browser
        build uses that to catch up when it can't draw 60 frames a second."""
        r = self.r
        if self.phase == "intro":
            self.age += 1
            r.frame += 1
            if draw:
                r.draw(0, {}, intro=self.age)
            if self.age > 170:
                self.phase, self.age = "fadein", 0
            return
        r.tick()
        fade = 0.0
        self.waiting = False
        if self.phase == "fadein":
            self.age += 1
            fade = 1 - self.age / 20
            if self.age >= 20:
                self.phase, self.age = "play", 0
        elif self.phase == "play":
            self._play_tick()
        elif self.phase in ("outro", "matchover"):
            self.age += 1
            hold = 150 if self.phase == "outro" else 330
            if self.phase == "outro" and self.age == 70:
                self.score_night()
            if self.age > hold:
                fade = min(1.0, (self.age - hold) / 20)
                if fade >= 1:
                    self._after_outro()
                    return
        if draw:
            t = min(1.0, self.tween / self.step_frames())
            r.draw(t, self.hud(), fade=fade)

    def step_frames(self):
        if self.you.done:
            return AI_FRAMES[self.speed]
        if self.held:                                # walking with a held key: brisker steps
            return max(2, STEP_FRAMES[self.speed] * 2 // 3)
        return STEP_FRAMES[self.speed]

    def _play_tick(self):
        r = self.r
        if r.ep_age < 30 or 0 <= r.alert_age < 14:
            return
        frames = self.step_frames()
        self.tween += 1
        if self.tween < frames:
            return
        self.tween = frames
        if self.stepped:
            r.end_step()
            self.stepped = False
        if all(e.done for e in self.envs):
            if all(th.outcome for th in r.thieves):
                self.phase, self.age = "outro", 0
            return
        if not self.you.done:
            if self.args.autopilot is not None:
                a = self.autopilot_move()
            elif self.queue:
                a, self.held = self.queue.pop(0), False
            else:
                a = self.held_move()
                self.held = a is not None
            if a is None:
                self.waiting = True
                return
            self.take_step(a)
        else:
            self.take_step(None)                     # you're done; the AI finishes its night
        self.stepped = True
        self.tween = 0

    def _after_outro(self):
        if self.phase == "outro":
            if self.match.done:
                w = self.match.winner
                word, col = {"you": ("YOU WIN THE MATCH", C["thief"]), "ai": ("THE AI WINS", AI_PINK),
                             "draw": ("ALL SQUARE", C["meh"])}[w]
                self.r.fx.stamp = fx.Stamp(word, f"{self.match.you} - {self.match.ai}  ·  ANY ARROW KEY FOR A REMATCH", col, angle=-5)
                self.sfx.play("win" if w == "you" else "lose", 0.8)
                self.phase, self.age = "matchover", 0
                return
            self.night_i += 1
            self.load_night()
            self.phase, self.age = "fadein", 0
        else:
            self.matches += 1
            if self.args.matches and self.matches >= self.args.matches:
                self.quit = True
                return
            self.new_match()

    def capture(self):
        """Fit the window onto the fixed recording canvas (museums differ in size)."""
        if not self.recorder:
            return
        cw, ch = self.recorder.size
        scr = self.r.screen
        w, h = scr.get_size()
        canvas = getattr(self, "_canvas", None) or pygame.Surface((cw, ch))
        self._canvas = canvas
        canvas.fill((4, 6, 14))
        k = min(cw / w, ch / h)
        img = scr if abs(k - 1) < 1e-3 else pygame.transform.smoothscale(scr, (int(w * k), int(h * k)))
        canvas.blit(img, ((cw - img.get_width()) // 2, (ch - img.get_height()) // 2))
        tobytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        self.recorder.proc.stdin.write(tobytes(canvas, "RGB")) if self.recorder.proc else None

    def present(self):
        if self.args.web:                            # every museum, centred on one fixed canvas
            self.display.fill((4, 6, 14))
            w, h = self.r.screen.get_size()
            self.display.blit(self.r.screen, ((WEB_CANVAS[0] - w) // 2, (WEB_CANVAS[1] - h) // 2))
        pygame.display.flip()

    async def run_async(self):
        """The browser loop (pygbag). Fixed timestep: the game logic always runs at
        60 ticks per real second; if the browser can only draw 15 frames a second,
        each drawn frame runs 4 ticks. So walking, stamps and pauses take the same
        real time on a slow laptop as on a fast one, just with fewer frames."""
        pygame.key.set_repeat()          # holding is handled by held_move(), not key-repeat events
        self.r.bloom_every = 2
        last, acc = time.perf_counter(), 0.0
        self._fps_t = []
        debug = self._web_debug()
        next_title = 0.0
        while not self.quit:
            for ev in pygame.event.get():
                self.handle(ev)
            now = time.perf_counter()
            acc += min(0.25, now - last)
            last = now
            n = min(10, int(acc * cfg.FPS))
            if n:
                acc -= n / cfg.FPS
                self._fps_t.append(now)
                for i in range(n):
                    self.frame(draw=(i == n - 1))
                    self.sfx.frame += 1
                self.r.bloom_every = 2
                self.present()
            if debug and now > next_title:            # ?debug in the URL: live stats in the tab title
                next_title = now + 1.0
                ts = self._fps_t[-30:]
                fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0
                debug.document.title = (f"{fps:.1f} fps | tick {self.r.frame} | step {self.you.steps} | "
                                        f"key {getattr(self, 'last_key_name', '-')} | overlays {''.join(sorted(self.r.overlays))}")
            await asyncio.sleep(0)

    @staticmethod
    def _web_debug():
        """The browser window, if the page was opened with ?debug (pygbag only)."""
        if sys.platform != "emscripten":
            return None
        try:
            import platform as web
            return web.window if "debug" in str(web.window.location.search) else None
        except Exception:
            return None

    def run(self):
        clock = pygame.time.Clock()
        pygame.key.set_repeat()
        running = True
        while running and not self.quit:
            for ev in pygame.event.get():
                running = self.handle(ev) and running
            self.frame()
            self.sfx.frame += 1
            self.capture()
            self.present()
            if not self.args.headless:
                clock.tick(cfg.FPS)
        if self.recorder:
            self.recorder.close()
            self._add_soundtrack()
        pygame.quit()

    def _add_soundtrack(self):
        """Mux the logged sound effects into the mp4 (ffmpeg), so the demo has sound."""
        import shutil
        import subprocess
        from sounds import soundtrack
        path = self.recorder.path
        if not (path.endswith(".mp4") and self.sfx.events and shutil.which("ffmpeg")):
            return
        wav = path[:-4] + "_sfx.wav"
        soundtrack(self.sfx.events, 60, self.sfx.frame, wav)
        tmp = path[:-4] + "_av.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-i", wav, "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "160k", "-shortest", tmp], check=True)
        os.replace(tmp, path)
        os.remove(wav)
        print(f"added soundtrack ({len(self.sfx.events)} sounds) -> {path}")


def main():
    Play(ARGS).run()


if __name__ == "__main__":
    main()
