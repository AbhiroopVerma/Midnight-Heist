"""
train.py: teach the thief. Headless, fast, no pygame.

    python train.py                       # Phase 1: Q-learning on the Grand Gallery (~1 min)
    python train.py --map atrium          # another museum (gallery / atrium / library)
    python train.py --rule sarsa          # SARSA
    python train.py --dyna 10             # Dyna-Q with 10 planning steps per real step
    python train.py --eps 0.1             # constant exploration instead of decaying
    python train.py --no-shaping          # no +2 for grabbing the gold
    python train.py --step-penalty 0.1    # make every step cost more

Writes:
    checkpoints/<map>_<tag>_ep<N>.npz   snapshots along the way (for the ghost race)
    checkpoints/<map>_<tag>_final.npz   the finished thief
    logs/<map>_<tag>_seed<S>.csv        the learning curve
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

import config as cfg
from agents.dyna import DynaQAgent
from agents.tabular import QAgent, encoder_for
from env import HeistEnv

HERE = os.path.dirname(os.path.abspath(__file__))


def epsilon_at(ep: int, total: int, const: float | None) -> float:
    """Linear decay from EPS_START to EPS_END over the first 70% of training,
    or a constant if one was given."""
    if const is not None:
        return const
    frac = min(1.0, ep / (cfg.EPS_DECAY_FRAC * total))
    return cfg.EPS_START + frac * (cfg.EPS_END - cfg.EPS_START)


def evaluate(agent, env: HeistEnv) -> dict:
    """Greedy test from EVERY possible start (guard position x searchlight phase).
    Everything is deterministic, so this is the exact win rate, not an estimate."""
    results = {"escape": 0, "caught": 0, "timeout": 0}
    steps = []
    for start in env.starts():
        s = env.reset(start)
        done = False
        while not done:
            s, r, done, info = env.step(agent.act(s, greedy=True))
        results[info["outcome"]] += 1
        steps.append(env.steps)
    n = sum(results.values())
    return {"win": results["escape"] / n, "caught": results["caught"] / n,
            "timeout": results["timeout"] / n, "steps": float(np.mean(steps))}


def bar(frac: float, width: int = 20) -> str:
    full = int(round(frac * width))
    return "#" * full + "." * (width - full)


def make_tag(rule, dyna, eps_const, shaping, step_penalty):
    tag = f"thief_{rule}"
    if dyna:
        tag += f"_dyna{dyna}"
    if eps_const is not None:
        tag += f"_eps{eps_const:g}"
    if not shaping:
        tag += "_noshaping"
    if step_penalty is not None:
        tag += f"_step{step_penalty:g}"
    return tag


def train(episodes=None, rule="q", seed=cfg.SEED, dyna=0, eps_const=None,
          shaping=True, step_penalty=None, tag=None, quiet=False, checkpoints=True,
          eval_every=cfg.EVAL_EVERY, q_init=0.0, potential=0.0, map_name=cfg.DEFAULT_MAP):
    episodes = episodes or cfg.MAPS[map_name]["episodes"]
    tag = tag or f"{map_name}_" + make_tag(rule, dyna, eps_const, shaping, step_penalty)
    env = HeistEnv(map_name, seed=seed)
    eval_env = HeistEnv(map_name, seed=seed + 1)
    for e in (env, eval_env):
        if not shaping:
            e.r_gold = 0.0
        if step_penalty is not None:
            e.r_step = -abs(step_penalty)
    env.shaping_k = potential                      # eval_env never gets the compass
    enc = encoder_for(env)
    if dyna:
        agent = DynaQAgent(enc, n_planning=dyna, rule=rule, seed=seed, q_init=q_init)
    else:
        agent = QAgent(enc, rule=rule, seed=seed, q_init=q_init)
    visits = np.zeros((env.museum.w, env.museum.h), dtype=np.int64)

    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    log_path = os.path.join(HERE, "logs", f"{tag}_seed{seed}.csv")
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "epsilon", "train_win", "train_return", "greedy_win",
                     "greedy_caught", "greedy_timeout", "greedy_steps", "seconds"])

    recent, recent_ret = [], []
    t0 = time.time()
    if not quiet:
        print(f"training {tag} (seed {seed}) on {cfg.MAPS[map_name]['title']} for {episodes:,} nights, "
              f"{len(env.starts())} possible starts")
    for ep in range(1, episodes + 1):
        agent.eps = epsilon_at(ep, episodes, eps_const)

        # ---- one episode: the core RL loop -------------------------------
        s = env.reset()
        a = agent.act(s)
        done = False
        ret = 0.0
        while not done:
            s2, r, done, info = env.step(a)
            a2 = agent.act(s2)                      # SARSA needs the next action
            # A timeout isn't a real ending, just the clock running out: keep
            # bootstrapping from s2 there. Only caught/escape are truly terminal.
            terminal = done and info["outcome"] != "timeout"
            agent.update(s, a, r, s2, a2, terminal)
            visits[env.tx, env.ty] += 1
            ret += r
            s, a = s2, a2
        recent.append(info["outcome"] == "escape")
        recent_ret.append(ret)
        # ------------------------------------------------------------------

        if checkpoints and ep in cfg.CHECKPOINT_AT:
            agent.save(os.path.join(HERE, "checkpoints", f"{tag}_ep{ep:06d}.npz"),
                       episode=ep, visits=visits)

        if ep % eval_every == 0 or ep == episodes:
            ev = evaluate(agent, eval_env)
            tw = float(np.mean(recent)) if recent else 0.0
            tr = float(np.mean(recent_ret)) if recent_ret else 0.0
            recent.clear()
            recent_ret.clear()
            writer.writerow([ep, round(agent.eps, 4), round(tw, 4), round(tr, 3), round(ev["win"], 4),
                             round(ev["caught"], 4), round(ev["timeout"], 4), round(ev["steps"], 2),
                             round(time.time() - t0, 1)])
            log.flush()
            if not quiet:
                print(f"ep {ep:7,d} | eps {agent.eps:.2f} | train win {tw:5.1%} | "
                      f"greedy win {ev['win']:5.1%} [{bar(ev['win'])}] "
                      f"caught {ev['caught']:5.1%} | {time.time() - t0:5.1f}s")

    log.close()
    if checkpoints:
        final = os.path.join(HERE, "checkpoints", f"{tag}_final.npz")
        agent.save(final, episode=episodes, visits=visits)
        if not quiet:
            print(f"\nsaved {final}\nlog   {log_path}")
    return agent


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the Midnight Heist thief")
    p.add_argument("--map", default=cfg.DEFAULT_MAP, choices=cfg.HEIST_MAPS)
    p.add_argument("--episodes", type=int, default=None, help="default: set per map in config.py")
    p.add_argument("--rule", choices=["q", "sarsa", "expected"], default="q")
    p.add_argument("--dyna", type=int, default=0, help="planning steps per real step (Dyna-Q)")
    p.add_argument("--eps", type=float, default=None, help="constant epsilon (default: decay 1 -> 0.05)")
    p.add_argument("--no-shaping", action="store_true", help="remove the +2 gold reward")
    p.add_argument("--step-penalty", type=float, default=None, help="cost per step (default 0.01)")
    p.add_argument("--seed", type=int, default=cfg.SEED)
    a = p.parse_args()
    train(a.episodes, a.rule, a.seed, a.dyna, a.eps, not a.no_shaping, a.step_penalty, map_name=a.map)
