"""
train.py: teach the thief. Headless, fast, no pygame.

    python train.py                      # Phase 1: Q-learning, 30k episodes
    python train.py --rule sarsa         # same thing with SARSA (Phase 2 preview)
    python train.py --episodes 5000 --seed 3

Writes:
    checkpoints/thief_<rule>_ep<N>.npz   snapshots along the way (for the ghost race)
    checkpoints/thief_<rule>_final.npz   the finished thief
    logs/phase1_<rule>_seed<S>.csv       the learning curve
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

import config as cfg
from agents.tabular import QAgent
from env import HeistEnv
from guards import PatrolGuard

HERE = os.path.dirname(os.path.abspath(__file__))


def epsilon_at(ep: int, total: int) -> float:
    """Linear decay from EPS_START to EPS_END over the first 70% of training."""
    frac = min(1.0, ep / (cfg.EPS_DECAY_FRAC * total))
    return cfg.EPS_START + frac * (cfg.EPS_END - cfg.EPS_START)


def evaluate(agent: QAgent, env: HeistEnv) -> dict:
    """Greedy test from EVERY guard starting point. The patrol is deterministic,
    so this is the exact win rate, not an estimate."""
    results = {"escape": 0, "caught": 0, "timeout": 0}
    steps = []
    for start in env.guard.starts(env.museum):
        s = env.reset(guard_start=start)
        done = False
        while not done:
            s, r, done, info = env.step(agent.act(s, greedy=True))
        results[info["outcome"]] += 1
        steps.append(env.steps)
    n = sum(results.values())
    return {"win": results["escape"] / n, "caught": results["caught"] / n,
            "timeout": results["timeout"] / n, "steps": float(np.mean(steps))}


def bar(frac: float, width: int = 24) -> str:
    full = int(round(frac * width))
    return "#" * full + "." * (width - full)


def train(episodes=cfg.EPISODES, rule="q", seed=cfg.SEED, quiet=False):
    env = HeistEnv(guard=PatrolGuard(), seed=seed)
    eval_env = HeistEnv(guard=PatrolGuard(), seed=seed + 1)
    agent = QAgent(rule=rule, seed=seed)
    visits = np.zeros((env.museum.w, env.museum.h), dtype=np.int64)

    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    log_path = os.path.join(HERE, "logs", f"phase1_{rule}_seed{seed}.csv")
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["episode", "epsilon", "train_win", "greedy_win",
                     "greedy_caught", "greedy_timeout", "greedy_steps"])

    recent = []          # outcomes of the last EVAL_EVERY training episodes
    t0 = time.time()
    for ep in range(1, episodes + 1):
        agent.eps = epsilon_at(ep, episodes)

        # ---- one episode: the core RL loop -------------------------------
        s = env.reset()
        a = agent.act(s)
        done = False
        while not done:
            s2, r, done, info = env.step(a)
            a2 = agent.act(s2)                       # SARSA needs the next action
            agent.update(s, a, r, s2, a2, done)
            visits[env.tx, env.ty] += 1
            s, a = s2, a2
        recent.append(info["outcome"] == "escape")
        # ------------------------------------------------------------------

        if ep in cfg.CHECKPOINT_AT:
            agent.save(os.path.join(HERE, "checkpoints", f"thief_{rule}_ep{ep:05d}.npz"),
                       episode=ep, visits=visits)

        if ep % cfg.EVAL_EVERY == 0 or ep == episodes:
            ev = evaluate(agent, eval_env)
            train_win = float(np.mean(recent)) if recent else 0.0
            recent.clear()
            writer.writerow([ep, round(agent.eps, 4), round(train_win, 4),
                             round(ev["win"], 4), round(ev["caught"], 4),
                             round(ev["timeout"], 4), round(ev["steps"], 2)])
            log.flush()
            if not quiet:
                print(f"ep {ep:6d} | eps {agent.eps:.2f} | train win {train_win:5.1%} | "
                      f"greedy win {ev['win']:5.1%} [{bar(ev['win'])}] "
                      f"caught {ev['caught']:5.1%} | {time.time() - t0:5.1f}s")

    log.close()
    final = os.path.join(HERE, "checkpoints", f"thief_{rule}_final.npz")
    agent.save(final, episode=episodes, visits=visits)
    if not quiet:
        print(f"\nsaved {final}\nlog   {log_path}")
    return agent


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the Midnight Heist thief")
    p.add_argument("--episodes", type=int, default=cfg.EPISODES)
    p.add_argument("--rule", choices=["q", "sarsa", "expected"], default="q")
    p.add_argument("--seed", type=int, default=cfg.SEED)
    args = p.parse_args()
    train(args.episodes, args.rule, args.seed)
