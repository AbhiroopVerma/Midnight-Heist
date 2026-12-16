"""
watch.py: watch your thief pull off the heist.

    python watch.py                          # the trained thief (checkpoints/thief_q_final.npz)
    python watch.py --random                 # Phase 0: a thief with no brain at all
    python watch.py --ckpt checkpoints/thief_q_ep01000.npz
    python watch.py --ghost                  # ghost race: 3 stages of training on one board
    python watch.py --record gifs/heist.gif --episodes 3

Keys: SPACE pause | 1 2 3 speed | N next night | H values | P policy | V visits
      L lit tiles | R record GIF | ESC quit
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def parse():
    p = argparse.ArgumentParser(description="Watch Midnight Heist")
    p.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "thief_q_final.npz"))
    p.add_argument("--random", action="store_true", help="brainless random thief (Phase 0)")
    p.add_argument("--ghost", action="store_true", help="ghost race between training stages")
    p.add_argument("--ghosts", nargs="*", help="checkpoints for the ghost race (oldest first)")
    p.add_argument("--speed", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--episodes", type=int, default=0, help="quit after this many nights (0 = forever)")
    p.add_argument("--record", default=None, help="record to .gif (or .mp4 if ffmpeg is installed)")
    p.add_argument("--headless", action="store_true", help="no window (for recording on a server)")
    p.add_argument("--no-intro", action="store_true")
    p.add_argument("--start", type=int, default=None, help="guard start index to begin from")
    p.add_argument("--overlays", default="L", help="overlays on at launch, e.g. LHP")
    return p.parse_args()


ARGS = parse()
if ARGS.headless:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np          # noqa: E402
import pygame               # noqa: E402

import config as cfg        # noqa: E402
from agents.tabular import QAgent   # noqa: E402
from env import HeistEnv, Museum    # noqa: E402
from guards import PatrolGuard      # noqa: E402
from render import Renderer         # noqa: E402

SPEED_FRAMES = {1: cfg.FRAMES_PER_STEP, 2: 4, 3: 1}
OUTRO_FRAMES = {1: 150, 2: 90, 3: 45}
GHOST_TINTS = [(255, 110, 180), (180, 140, 255), None]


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
                     "-crf", "18", "-pix_fmt", "yuv420p", self.path], stdin=subprocess.PIPE)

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
            from PIL import Image                      # comes with matplotlib
            imgs = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=192)
                    for f in self.frames]
            imgs[0].save(self.path, save_all=True, append_images=imgs[1:], duration=33, loop=0,
                         optimize=False, disposal=1)
        print(f"saved recording -> {self.path}")


# --------------------------------------------------------------------------
# The director: runs nights, feeds the renderer, handles keys
# --------------------------------------------------------------------------
class Director:
    def __init__(self, args):
        self.args = args
        self.museum = Museum()
        self.guard_policy = PatrolGuard()
        self.starts = self.guard_policy.starts(self.museum)
        self.start_i = (args.start or 0) % len(self.starts)

        # ---- brains ----
        self.agents, self.labels, self.tints, self.alphas = [], [], [], []
        main_q, visits, mark = None, None, None
        if args.random:
            self.agents, self.labels, self.tints, self.alphas = [None], [None], [None], [255]
            subtitle = "PHASE 0  ·  RANDOM THIEF (NO BRAIN)"
        elif args.ghost:
            paths = args.ghosts or self._default_ghosts()
            for i, pth in enumerate(paths):
                ag = QAgent.load(pth)
                ep = int(ag.meta.get("episode", 0))
                self.agents.append(ag)
                self.labels.append(f"EP {ep:,}")
                self.tints.append(GHOST_TINTS[-len(paths):][i] if len(paths) <= 3 else None)
                self.alphas.append(255 if i == len(paths) - 1 else 200)
            main_q = self.agents[-1].Q
            subtitle = "PHASE 1  ·  GHOST RACE"
        else:
            if not os.path.exists(args.ckpt):
                sys.exit(f"No checkpoint at {args.ckpt}. Run `python train.py` first (takes ~10 s), "
                         f"or `python watch.py --random` for the brainless thief.")
            ag = QAgent.load(args.ckpt)
            self.agents, self.labels, self.tints, self.alphas = [ag], [None], [None], [255]
            main_q = ag.Q
            visits = ag.meta.get("visits")
            mark = int(ag.meta.get("episode", 0))
            subtitle = f"PHASE 1  ·  Q-LEARNING THIEF  ·  EP {mark:,}"

        self.r = Renderer(self.museum, title_sub=subtitle)
        self.r.overlays = set(args.overlays.upper())
        self.r.set_brain(main_q, visits, [] if args.random else self._load_curve(), mark)
        self.rng = np.random.default_rng(0)

        self.speed = args.speed
        self.paused = False
        self.recorder = Recorder(args.record, (self.r.W, self.r.H)) if args.record else None
        self.key_recorder = None
        self.score = {"escape": 0, "caught": 0, "timeout": 0, "history": []}
        self.nights = 0
        self.phase = "intro" if not args.no_intro else "fadein"
        self.age = 0
        self.envs = []
        self.start_night()

    # ---- data ---------------------------------------------------------------
    def _default_ghosts(self):
        ck = os.path.join(HERE, "checkpoints")
        want = ["thief_q_ep00250.npz", "thief_q_ep03000.npz", "thief_q_final.npz"]
        paths = [os.path.join(ck, w) for w in want if os.path.exists(os.path.join(ck, w))]
        if len(paths) < 2:
            sys.exit("Ghost race needs checkpoints. Run `python train.py` first.")
        return paths

    def _load_curve(self):
        files = sorted(glob.glob(os.path.join(HERE, "logs", "phase1_q_seed*.csv")))
        if not files:
            return []
        with open(files[0]) as f:
            return [(int(r["episode"]), float(r["greedy_win"])) for r in csv.DictReader(f)]

    # ---- nights ---------------------------------------------------------------
    def start_night(self):
        start = self.starts[self.start_i % len(self.starts)]
        self.start_i += 1
        self.envs = []
        for _ in self.agents:
            env = HeistEnv(museum=self.museum, guard=self.guard_policy)
            env.reset(guard_start=start)
            self.envs.append(env)
        self.ret = 0.0
        self.last_q, self.last_a = None, None
        self.r.new_episode([self.museum.spawn] * len(self.envs), self.labels, self.tints, self.alphas,
                           guard=((start[0], start[1]), start[2]))
        main = self.envs[-1]
        if self.agents[-1] is not None:
            self.last_q = self.agents[-1].Q[main.state()].copy()
        self.tween = SPEED_FRAMES[self.speed]       # "finished" so the next frame takes a step
        self._stepped = False
        self.descend = 28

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
                a = int(self.rng.integers(cfg.N_ACTIONS))
                q = None
            else:
                q = ag.Q[s].copy()
                a = ag.act(s, greedy=True)
            p = env.snapshot()
            s2, rwd, done, info = env.step(a)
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
        badge.append({1: "1x", 2: "3x", 3: "TURBO"}[self.speed])
        if self.args.ghost and self.envs[-1].done and not all(e.done for e in self.envs):
            badge.append(">> FAST FORWARD")
        if self.key_recorder or self.recorder:
            badge.append("REC   ")
        h = {"episode": self.nights + 1, "step": self.envs[-1].steps, "status": self.status(),
             "ret": self.ret, "q": self.last_q, "action": self.last_a, "score": self.score,
             "badge": "  ".join(badge), "brainless": self.args.random}
        if self.args.ghost:
            h["ghosts"] = [(lab, tint or cfg.C["thief"], env.outcome if self.r.thieves[i].outcome else None)
                           for i, (lab, tint, env) in enumerate(zip(self.labels, self.tints, self.envs))]
        return h

    # ---- input -----------------------------------------------------------------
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
        elif k in (pygame.K_1, pygame.K_2, pygame.K_3):
            self.speed = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3}[k]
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

    # ---- one frame ----------------------------------------------------------------
    def frame(self):
        r = self.r
        if self.phase == "intro":
            self.age += 1
            r.frame += 1
            r.draw(0, {}, intro=self.age)
            if self.age > 120:
                self.phase, self.age = "fadein", 0
            return
        if not self.paused:
            r.tick()
        fade = 0.0
        if self.phase == "fadein":
            self.age += 1
            fade = 1 - self.age / 18
            if self.age >= 18:
                self.phase, self.age = "play", 0
        if self.phase == "play" and not self.paused:
            if r.ep_age < self.descend:
                pass                                            # thief still dropping in
            elif r.alert_age >= 0 and r.alert_age < 10:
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
            if self.age > OUTRO_FRAMES[self.speed]:
                fade = (self.age - OUTRO_FRAMES[self.speed]) / 18
                if fade >= 1:
                    self.nights += 1
                    if self.args.episodes and self.nights >= self.args.episodes:
                        self.done = True
                        return
                    self.start_night()
                    self.phase, self.age = "fadein", 0
        t = min(1.0, self.tween / self.step_frames())
        r.draw(t, self.hud(), fade=fade)

    def step_frames(self):
        """Frames per env step. In a ghost race, fast-forward once the best brain is done."""
        f = SPEED_FRAMES[self.speed]
        if self.args.ghost and self.envs[-1].done:
            f = max(1, f // 3)
        return f

    def run(self):
        clock = pygame.time.Clock()
        self.done = False
        running = True
        while running and not self.done:
            for ev in pygame.event.get():
                running = self.handle(ev) and running
            self.frame()
            if self.recorder:
                self.recorder.add(self.r)
            if self.key_recorder:
                self.key_recorder.add(self.r)
            self.r.present()
            if not self.args.headless:
                clock.tick(cfg.FPS)
        for rec in (self.recorder, self.key_recorder):
            if rec:
                rec.close()
        pygame.quit()


if __name__ == "__main__":
    Director(ARGS).run()
