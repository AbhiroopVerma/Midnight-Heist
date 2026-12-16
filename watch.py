"""
watch.py: watch your thief pull off the heist.

    python watch.py                     # the trained thief in the Grand Gallery
    python watch.py --map library       # other museums: gallery / atrium / library  (or press M)
    python watch.py --map grand         # Phase 4: the Grand Museum, linear brain (14 numbers)
    python watch.py --linear            # Phase 4 brain on any museum (it's never seen most of them)
    python watch.py --arena             # Phase 3: thief vs a guard that LEARNED to hunt
    python watch.py --arena --round 3   # an earlier generation of the arms race
    python watch.py --random            # Phase 0: a thief with no brain at all
    python watch.py --ghost             # ghost race: 3 stages of training on one board
    python watch.py --duel              # Phase 2: Q-learning vs SARSA, same night, same guard
    python watch.py --ckpt checkpoints/thief_q_ep010000.npz
    python watch.py --record gifs/heist.mp4 --episodes 3

Keys: SPACE pause | 1 2 3 4 speed | N next night | M next museum | H values | P policy
      V visits | L lit tiles | R record GIF | ESC quit
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    p = argparse.ArgumentParser(description="Watch Midnight Heist")
    p.add_argument("--map", default=None, help="gallery / atrium / library")
    p.add_argument("--ckpt", default=None, help="a specific thief checkpoint")
    p.add_argument("--linear", action="store_true", help="Phase 4: the 14-feature linear brain")
    p.add_argument("--brain", default="universal", help="linear: which museum's brain (default: trained on all four)")
    p.add_argument("--arena", action="store_true", help="Phase 3: thief vs learned guard (run arena.py first)")
    p.add_argument("--league", action="store_true", help="arena: use the league-trained brains")
    p.add_argument("--round", type=int, default=None, help="arena: which generation (default: final)")
    p.add_argument("--random", action="store_true", help="brainless random thief (Phase 0)")
    p.add_argument("--ghost", action="store_true", help="ghost race between training stages")
    p.add_argument("--ghosts", nargs="*", help="checkpoints for the ghost race (oldest first)")
    p.add_argument("--duel", action="store_true", help="Q-learning vs SARSA (run experiments.py cliff first)")
    p.add_argument("--speed", type=int, default=1, choices=[1, 2, 3, 4])
    p.add_argument("--episodes", type=int, default=0, help="quit after this many nights (0 = forever)")
    p.add_argument("--record", default=None, help="record to .mp4 (needs ffmpeg) or .gif")
    p.add_argument("--headless", action="store_true", help="no window (for recording on a server)")
    p.add_argument("--no-intro", action="store_true")
    p.add_argument("--start", type=int, default=None, help="which guard start to begin from")
    p.add_argument("--overlays", default="L", help="overlays on at launch, e.g. LHP")
    p.add_argument("--tile", type=int, default=None, help="pixels per tile (default: fit the screen)")
    return p.parse_args()


ARGS = parse()
if ARGS.headless:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np          # noqa: E402
import pygame               # noqa: E402

import config as cfg        # noqa: E402
cfg.MAPS = dict(cfg.MAPS)
from agents.linear import LinearAgent   # noqa: E402
from agents.tabular import QAgent   # noqa: E402
from env import HeistEnv, Museum    # noqa: E402
from render import Renderer         # noqa: E402

GHOST_TINTS = [(255, 110, 180), (180, 140, 255), None]
SPEED_NAME = {1: "1x", 2: "2x", 3: "6x", 4: "TURBO"}
GUARD_ACTIONS = ["NORTH", "SOUTH", "WEST", "EAST", "TURN"]
CK = os.path.join(HERE, "checkpoints")


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
class Recorder:
    """mp4 via an ffmpeg pipe if possible, otherwise a GIF via Pillow."""

    def __init__(self, path, size):
        self.path, self.size = path, size
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.proc = None
        self.frames = []
        self.n = 0
        if path.endswith(".mp4"):
            if not shutil.which("ffmpeg"):
                print("ffmpeg not found, recording a GIF instead")
                self.path = path[:-4] + ".gif"
            else:
                w, h = size
                self.proc = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{w}x{h}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                     "-crf", "19", "-pix_fmt", "yuv420p", self.path], stdin=subprocess.PIPE)

    def add(self, renderer):
        self.n += 1
        if self.proc:
            self.proc.stdin.write(renderer.frame_rgb())
        elif self.n % 2 == 0:                                  # GIF: 30 fps, half size
            small = pygame.transform.smoothscale(renderer.screen, (self.size[0] // 2, self.size[1] // 2))
            self.frames.append(np.transpose(pygame.surfarray.array3d(small), (1, 0, 2)))

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.frames:
            from PIL import Image
            imgs = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=192) for f in self.frames]
            imgs[0].save(self.path, save_all=True, append_images=imgs[1:], duration=33, loop=0, optimize=False, disposal=1)
        print(f"saved recording -> {self.path}")


# --------------------------------------------------------------------------
# The director: runs nights, feeds the renderer, handles keys
# --------------------------------------------------------------------------
class Director:
    def __init__(self, args, map_name):
        self.args = args
        self.map_name = map_name
        self.museum = Museum(map_name)
        spec = self.museum.spec
        probe = HeistEnv(map_name, museum=self.museum)
        self.starts = probe.starts()
        self.start_i = (args.start or 0) % len(self.starts)
        self.max_steps = probe.max_steps
        self.guard_agent = None
        self.switch_map = False

        self.agents, self.labels, self.tints, self.alphas = [], [], [], []
        qfunc, visits, mark, curve, curve_title = None, None, None, [], None
        self.mode = "single"
        title = spec["title"]
        if args.arena:
            self.mode = "arena"
            self.kind = "league" if args.league else "naive"
            self.probe = probe
            if not os.path.exists(os.path.join(CK, f"penthouse_{self.kind}_thief_r01.npz")):
                sys.exit("The arena needs Phase 3 brains. Run `python arena.py` first (about 5 minutes).")
            self.rounds = len([f for f in os.listdir(CK) if f.startswith(f"penthouse_{self.kind}_thief_r")])
            # replay: night 1 = thief gen 1 vs guard gen 0, night 2 = thief 1 vs guard 1, night 3 = thief 2 vs guard 1...
            self.half = 2 * (args.round - 1) + 1 if args.round else 1
            self.agents, self.labels, self.tints, self.alphas = [None], [None], [None], [255]
            self._load_arena_pair()
            qfunc = lambda st: self.agents[0].q(st)                       # noqa: E731
            subtitle = f"PHASE 3  ·  ARMS RACE REPLAY  ·  {self.kind.upper()}"
            curve, curve_title = self._arms_curve(self.kind), "ARMS RACE  (THIEF WIN RATE BY ROUND)"
            mark = self._half_x()
        elif args.random:
            self.agents, self.labels, self.tints, self.alphas = [None], [None], [None], [255]
            subtitle = f"{title}  ·  RANDOM THIEF"
        elif args.duel:
            self.mode = "duel"
            for path, label, tint in ((os.path.join(CK, "duel_sarsa.npz"), "SARSA", (255, 110, 180)),
                                      (os.path.join(CK, "duel_q.npz"), "Q-LEARNING", None)):
                if not os.path.exists(path):
                    sys.exit("The duel needs Phase 2 brains. Run `python experiments.py cliff` first.")
                self.agents.append(QAgent.load(path, probe))
                self.labels.append(label)
                self.tints.append(tint)
                self.alphas.append(255)
            for i, ag in enumerate(self.agents):        # both keep slipping 10% of the time
                ag.eps = 0.1
                ag.rng.seed(1000 + i)
            qfunc = self.agents[-1].q
            subtitle = "PHASE 2  ·  Q-LEARNING vs SARSA"
        elif args.ghost:
            self.mode = "ghost"
            paths = args.ghosts or self._default_ghosts()
            for i, pth in enumerate(paths):
                ag = QAgent.load(pth, probe)
                ep = int(ag.meta.get("episode", 0))
                self.agents.append(ag)
                self.labels.append(f"EP {ep:,}")
                self.tints.append(GHOST_TINTS[-len(paths):][i] if len(paths) <= 3 else None)
                self.alphas.append(255 if i == len(paths) - 1 else 215)
            qfunc = self.agents[-1].q
            subtitle = f"{title}  ·  GHOST RACE"
            curve = self._load_curve()
        elif self._use_linear(args, map_name):
            path = args.ckpt or self._linear_path(args.brain if args.linear else map_name)
            ag = LinearAgent.load(path, self.museum)
            self.agents, self.labels, self.tints, self.alphas = [ag], [None], [None], [255]
            qfunc = ag.q
            src = str(ag.meta.get("trained_on", "?"))
            seen = map_name in src.split(",")
            subtitle = f"{title.replace('THE ', '')}  ·  {'LINEAR BRAIN' if seen else 'NEVER SEEN IT'}"
            self.linear_src = src
            curve, curve_title = self._linear_curve(), "HOW IT LEARNED  (GRAND MUSEUM, WIN RATE)"
        else:
            path = args.ckpt or os.path.join(CK, f"{map_name}_thief_q_final.npz")
            if not os.path.exists(path):
                sys.exit(f"No checkpoint at {path}. Run `python train.py --map {map_name}` first, "
                         f"or `python watch.py --random` for the brainless thief.")
            ag = QAgent.load(path, probe)
            self.agents, self.labels, self.tints, self.alphas = [ag], [None], [None], [255]
            qfunc = ag.q
            visits = ag.meta.get("visits")
            mark = int(ag.meta.get("episode", 0))
            subtitle = f"{title}  ·  {mark // 1000}K NIGHTS"
            curve = self._load_curve()

        self.r = Renderer(self.museum, title_sub=subtitle, tile=args.tile)
        self.r.overlays = set(args.overlays.upper())
        self.r.set_brain(qfunc, visits, curve, mark, curve_title)
        self.rng = np.random.default_rng(0)

        self.speed = args.speed
        self.paused = False
        self.recorder = Recorder(args.record, (self.r.W, self.r.H)) if args.record else None
        self.key_recorder = None
        self.score = {"escape": 0, "caught": 0, "timeout": 0, "history": []}
        self.nights = 0
        self.phase = "intro" if not args.no_intro else "fadein"
        self.age = 0
        self.done = False
        self.start_night()

    # ---- data -------------------------------------------------------------
    @staticmethod
    def _linear_path(name):
        path = os.path.join(CK, f"{name}_thief_linear.npz")
        if not os.path.exists(path):
            sys.exit(f"No linear brain at {path}. Run `python phase4.py` first (about 10 minutes).")
        return path

    @staticmethod
    def _use_linear(args, map_name):
        if args.linear or (args.ckpt and "linear" in args.ckpt):
            return True
        return not args.ckpt and not os.path.exists(os.path.join(CK, f"{map_name}_thief_q_final.npz"))

    def _linear_curve(self):
        path = os.path.join(HERE, "logs", "phase4_results.json")
        if not os.path.exists(path):
            return []
        import json
        with open(path) as f:
            c = json.load(f)["big"]["linear"][0]
        return [(e, w) for e, w, _ in c]

    def _default_ghosts(self):
        """An early brain, the last one before it figured the museum out, and the final one."""
        m = self.map_name
        final = os.path.join(CK, f"{m}_thief_q_final.npz")
        early = os.path.join(CK, f"{m}_thief_q_ep005000.npz")
        mids = sorted(f for f in os.listdir(CK) if f.startswith(f"{m}_thief_q_ep"))
        wins = dict(self._load_curve())
        before = [f for f in mids if wins.get(int(f[-10:-4]), 1.0) < 0.5 and f != os.path.basename(early)]
        paths = [p for p in (early, os.path.join(CK, before[-1]) if before else None, final) if p and os.path.exists(p)]
        if len(paths) < 2:
            sys.exit(f"The ghost race needs checkpoints. Run `python train.py --map {m}` first.")
        return paths

    def _load_curve(self):
        path = os.path.join(HERE, "logs", f"{self.map_name}_thief_q_seed0.csv")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [(int(r["episode"]), float(r["greedy_win"])) for r in csv.DictReader(f)]

    # ---- arena replay -------------------------------------------------------
    def _half_x(self):
        r = (self.half + 1) // 2
        return r - 0.5 if self.half % 2 == 1 else r

    def _load_arena_pair(self):
        r = (self.half + 1) // 2
        g = r - 1 if self.half % 2 == 1 else r
        self.agents[0] = QAgent.load(os.path.join(CK, f"penthouse_{self.kind}_thief_r{r:02d}.npz"), self.probe)
        if g == 0:
            from agents.tabular import FullEncoder
            self.guard_agent = QAgent(FullEncoder(self.probe), eps=0.0, seed=0)   # untrained guard
        else:
            self.guard_agent = QAgent.load(os.path.join(CK, f"penthouse_{self.kind}_guard_r{g:02d}.npz"), self.probe)
        self.gens = (r, g)

    def _arms_curve(self, kind):
        path = os.path.join(HERE, "logs", f"penthouse_{kind}_arms.csv")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            rows = list(csv.DictReader(f))
        return [(int(r["round"]) - (0.5 if r["trained"] == "thief" else 0), float(r["thief_win"])) for r in rows]

    # ---- nights -------------------------------------------------------------
    def start_night(self):
        if self.mode == "arena" and self.nights > 0 and not self.args.round:
            self.half = self.half % (2 * self.rounds) + 1                 # next half-round
            self._load_arena_pair()
            self.r.curve_mark = self._half_x()
        start = self.starts[self.start_i % len(self.starts)]
        self.start_i += 7                       # hop around the patrol so nights feel different
        self.envs = []
        for _ in self.agents:
            env = HeistEnv(self.map_name, museum=self.museum)
            env.reset(start)
            self.envs.append(env)
        self.ret = 0.0
        self.last_q, self.last_a = None, None
        self.last_gq, self.last_ga = None, None
        self.last_why = None
        self.r.new_episode([self.museum.spawn] * len(self.envs), self.labels, self.tints, self.alphas,
                           snap=self.envs[-1].snapshot())
        if self.agents[-1] is not None:
            self.last_q = self.agents[-1].q(self.envs[-1].state()).copy()
        if self.guard_agent is not None:
            self.last_gq = self.guard_agent.q(self.envs[-1].state()).copy()
        self.tween = self.step_frames()
        self._stepped = False

    def take_step(self):
        prevs, news, infos = [], [], []
        guard_new = None
        for i, (env, ag) in enumerate(zip(self.envs, self.agents)):
            if env.done:
                prevs.append(None)
                news.append(None)
                infos.append({})
                continue
            s = env.state()
            if ag is None:
                a, q = int(self.rng.integers(cfg.N_ACTIONS)), None
            else:
                q = ag.q(s).copy()
                a = ag.act(s, greedy=self.mode != "duel")
                if i == len(self.envs) - 1 and isinstance(ag, LinearAgent):
                    self.last_why = ag.explain(s, a, top=4)
            p = env.snapshot()
            ga = None
            if self.guard_agent is not None:
                self.last_gq = self.guard_agent.q(s).copy()
                ga = self.last_ga = self.guard_agent.act(s, greedy=True)
            s2, rwd, done, info = env.step(a, ga)
            n = env.snapshot()
            prevs.append(p)
            news.append(n)
            infos.append(info)
            if not done or guard_new is None:
                guard_new = n            # every running env shares the same guard
            if i == len(self.envs) - 1:
                self.ret += rwd
                self.last_q, self.last_a = q, a
                if done:
                    self.score[info["outcome"]] += 1
                    self.score["history"].append(info["outcome"])
        self.r.start_step(prevs, news, infos, guard_new)

    def step_frames(self):
        f = cfg.SPEED_FRAMES[self.speed]
        if self.mode in ("ghost", "duel") and self.envs and self.envs[-1].done:
            f = max(1, f // 3)            # fast-forward once the best brain is done
        return f

    def status(self):
        main = self.envs[-1]
        th = self.r.thieves[-1]
        if th.outcome == "caught":
            return "BUSTED", cfg.C["bad"]
        if th.outcome == "escape":
            return "ESCAPED", cfg.C["good"]
        if th.outcome == "timeout":
            return "OUT OF TIME", cfg.C["meh"]
        if self.r.danger:
            return "EXPOSED", cfg.C["danger"]
        if main.has_gold and th.has_gold:
            return "CARRYING THE GOLD", cfg.C["gold"]
        return "SNEAKING", cfg.C["thief"]

    def hud(self):
        badge = []
        if self.paused:
            badge.append("PAUSED")
        badge.append(SPEED_NAME[self.speed])
        if self.mode in ("ghost", "duel") and self.envs[-1].done and not all(e.done for e in self.envs):
            badge.append(">> FAST FORWARD")
        if self.key_recorder or self.recorder:
            badge.append("REC   ")
        main = self.envs[-1]
        h = {"episode": self.nights + 1, "step": main.steps, "status": self.status(),
             "ret": self.ret, "q": self.last_q, "action": self.last_a, "score": self.score,
             "badge": "  ".join(badge), "brainless": self.args.random, "state": main.state(),
             "max_steps": self.max_steps, "why": self.last_why}
        if self.guard_agent is not None:
            h["guard_q"], h["guard_action"], h["guard_mode"] = self.last_gq, self.last_ga, "HUNTING"
            tr, gg = self.gens
            turn = "THIEF JUST TRAINED" if tr > gg else "GUARD JUST TRAINED"
            h["night_title"] = f"ROUND {tr}"
            h["night_sub"] = f"THIEF GEN {tr} vs GUARD GEN {gg}  ·  {turn}"
        if self.mode in ("ghost", "duel"):
            h["ghosts"] = [(lab, tint or cfg.C["thief"], env.outcome if self.r.thieves[i].outcome else None)
                           for i, (lab, tint, env) in enumerate(zip(self.labels, self.tints, self.envs))]
            if self.mode == "duel":
                h["ghost_title"] = "DUEL  ·  SAME NIGHT, SAME GUARD"
                h["blurb"] = ["Both thieves make a random move 10% of the time.",
                              "Q-learning learned the best route as if it never slips.",
                              "SARSA learned knowing it WILL slip, so it keeps a",
                              "tile between itself and the light. (S&B Example 6.6)"]
            else:
                h["blurb"] = ["Same night, same guard: one brain at three ages.",
                              "Early on it barely leaves the skylight. Then, around",
                              "40k nights, the route clicks into place."]
        return h

    # ---- input ----------------------------------------------------------------
    def handle(self, ev):
        if ev.type == pygame.QUIT:
            return False
        if ev.type != pygame.KEYDOWN:
            return True
        if self.phase == "intro":
            self.phase, self.age = "fadein", 0
            return True
        k = ev.key
        if k == pygame.K_ESCAPE:
            return False
        if k == pygame.K_SPACE:
            self.paused = not self.paused
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.speed = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3, pygame.K_4: 4}[k]
        elif k == pygame.K_m and self.mode in ("single", "ghost") and not self.args.random:
            self.switch_map = True
        elif k == pygame.K_n:
            self.nights += 1
            self.start_night()
            self.phase, self.age = "fadein", 0
        elif k == pygame.K_r:
            if self.key_recorder:
                self.key_recorder.close()
                self.key_recorder = None
            else:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                self.key_recorder = Recorder(os.path.join(HERE, "gifs", f"heist_{stamp}.gif"), (self.r.W, self.r.H))
        else:
            name = pygame.key.name(k).upper()
            if name in ("H", "P", "V", "L"):
                self.r.overlays ^= {name}
        return True

    # ---- one frame --------------------------------------------------------------
    def frame(self):
        r = self.r
        if self.phase == "intro":
            self.age += 1
            r.frame += 1
            r.draw(0, {}, intro=self.age)
            if self.age > 150:
                self.phase, self.age = "fadein", 0
            return
        if not self.paused:
            r.tick()
        fade = 0.0
        if self.phase == "fadein":
            self.age += 1
            fade = 1 - self.age / 24
            if self.age >= 24:
                self.phase, self.age = "play", 0
        if self.phase == "play" and not self.paused:
            if r.ep_age < 34:
                pass                                            # thief still dropping in
            elif 0 <= r.alert_age < 14:
                pass                                            # hit-stop on BUSTED
            else:
                self.tween += 1
                if self.tween >= self.step_frames():
                    if self._stepped:
                        r.end_step()
                        self._stepped = False
                    if all(e.done for e in self.envs):
                        if all(th.outcome for th in r.thieves):
                            self.phase, self.age = "outro", 0
                    else:
                        self.take_step()
                        self._stepped = True
                        self.tween = 0
        elif self.phase == "outro" and not self.paused:
            self.age += 1
            hold = cfg.OUTRO_FRAMES[self.speed]
            if self.age > hold:
                fade = (self.age - hold) / 24
                if fade >= 1:
                    self.nights += 1
                    if self.args.episodes and self.nights >= self.args.episodes:
                        self.done = True
                        return
                    self.start_night()
                    self.phase, self.age = "fadein", 0
        t = min(1.0, self.tween / self.step_frames())
        r.draw(t, self.hud(), fade=fade)

    def run(self):
        clock = pygame.time.Clock()
        running = True
        while running and not self.done and not self.switch_map:
            for ev in pygame.event.get():
                running = self.handle(ev) and running
            self.frame()
            for rec in (self.recorder, self.key_recorder):
                if rec:
                    rec.add(self.r)
            self.r.present()
            if not self.args.headless:
                clock.tick(cfg.FPS)
        for rec in (self.recorder, self.key_recorder):
            if rec:
                rec.close()
        return "switch" if (self.switch_map and running) else "quit"


def trained_maps():
    return [m for m in cfg.HEIST_MAPS + cfg.BIG_MAPS
            if os.path.exists(os.path.join(CK, f"{m}_thief_q_final.npz"))
            or os.path.exists(os.path.join(CK, "universal_thief_linear.npz"))
            or os.path.exists(os.path.join(CK, f"{m}_thief_linear.npz"))]


def main(args):
    if args.arena:
        Director(args, "penthouse").run()
    elif args.duel:
        Director(args, "gallery").run()
    else:
        m = args.map or cfg.DEFAULT_MAP
        while True:
            if Director(args, m).run() != "switch":
                break
            maps = trained_maps() or cfg.HEIST_MAPS
            m = maps[(maps.index(m) + 1) % len(maps)] if m in maps else maps[0]
            args.no_intro = True
            args.ckpt = None
    pygame.quit()


if __name__ == "__main__":
    main(ARGS)
