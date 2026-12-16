"""
experiments.py: Phase 2. Change one thing, train a few seeds, compare.

    python experiments.py                 # everything (about 10-15 min on 2 cores)
    python experiments.py rules dyna      # just some of them
    python experiments.py --seeds 5       # more seeds = smoother curves

Experiments
  rules    Q-learning vs SARSA vs Expected SARSA                 (Ch 6)
  cliff    Q-learning vs SARSA with epsilon stuck at 0.1:
           which one plays it safe? (Cliff Walking, Example 6.6)  (Ch 6.5)
  dyna     Dyna-Q with 0, 5, 20 planning steps                    (Ch 8)
  rewards  +2 gold bonus vs nothing vs distance "compass" vs optimism
  step     cost per step: 0 vs 0.01 vs 0.1

Writes plots/phase2_<experiment>.png and plots/phase2_results.md
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

import config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))

EXPERIMENTS = {
    "rules": dict(title="Which update rule learns fastest?", episodes=40_000, variants=[
        ("Q-learning", dict(rule="q")),
        ("SARSA", dict(rule="sarsa")),
        ("Expected SARSA", dict(rule="expected")),
    ]),
    "cliff": dict(title="Exploring forever (eps = 0.1): who plays it safe?", episodes=60_000, variants=[
        ("Q-learning", dict(rule="q", eps_const=0.1)),
        ("SARSA", dict(rule="sarsa", eps_const=0.1)),
    ]),
    "dyna": dict(title="Does planning (Dyna-Q) speed things up?", episodes=20_000, variants=[
        ("n = 0 (plain Q)", dict(dyna=0)),
        ("n = 5", dict(dyna=5)),
        ("n = 20", dict(dyna=20)),
    ]),
    "rewards": dict(title="How should we pay the thief?", episodes=40_000, variants=[
        ("+2 for the gold (default)", dict()),
        ("escape reward only", dict(shaping=False)),
        ("distance compass", dict(potential=0.3)),
        ("optimistic start (Q0 = 5)", dict(shaping=False, q_init=5.0)),
    ]),
    "step": dict(title="How much should each step cost?", episodes=40_000, variants=[
        ("free (0)", dict(step_penalty=0.0)),
        ("0.01 (default)", dict(step_penalty=0.01)),
        ("0.1", dict(step_penalty=0.1)),
    ]),
}


def _slug(s):
    return "".join(c if c.isalnum() else "_" for c in s.lower()).strip("_")


def run_one(job):
    """One training run in a worker process."""
    from train import train
    exp, name, kw, seed, episodes = job
    tag = f"p2_{exp}_{_slug(name)}"
    t0 = time.time()
    agent = train(episodes=episodes, seed=seed, tag=tag, quiet=True,
                  checkpoints=False, eval_every=1000, **kw)
    if exp == "cliff" and seed == 0:                     # keep these brains for the duel
        os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
        agent.save(os.path.join(HERE, "checkpoints", f"duel_{kw['rule']}.npz"),
                   episode=episodes, label=name)
    safety = close_calls(agent) if exp == "cliff" else None
    return exp, name, seed, time.time() - t0, safety


def close_calls(agent):
    """Run the greedy policy from every start; count steps spent right next to
    a lit tile (one wrong move from getting caught), plus the average length."""
    from env import HeistEnv
    env = HeistEnv()
    near, steps, wins = 0, 0, 0
    for st in env.starts():
        s = env.reset(st)
        done = False
        while not done:
            s, r, done, info = env.step(agent.act(s, greedy=True))
            lit = env.guard_cone() | env.search_cone() | {(env.gx, env.gy)}
            if not done and any((env.tx + dx, env.ty + dy) in lit for dx, dy in cfg.DIR_VEC):
                near += 1
        steps += env.steps
        wins += info["outcome"] == "escape"
    n = len(env.starts())
    return {"close_calls": near / n, "steps": steps / n, "win": wins / n}


def load_runs(exp, name, seeds):
    runs = []
    for s in range(seeds):
        p = os.path.join(HERE, "logs", f"p2_{exp}_{_slug(name)}_seed{s}.csv")
        if os.path.exists(p):
            with open(p) as f:
                rows = list(csv.DictReader(f))
            runs.append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    return runs


def plot(exp, spec, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BG, PANEL, TEXT, DIM, GRID = "#070a16", "#0e1326", "#e6e9f2", "#8a93b2", "#1e2645"
    cols = ["#4fc3f7", "#ff6eb4", "#ffc94a", "#3ddc97", "#b48cff"]
    plt.rcParams.update({"text.color": TEXT, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM})
    two = exp in ("dyna", "cliff", "rules")
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(13 if two else 8.5, 5))
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(BG)
    for ax in axes:
        ax.set_facecolor(PANEL)
        ax.grid(color=GRID, lw=0.8)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    for c, (name, _) in zip(cols, spec["variants"]):
        runs = load_runs(exp, name, seeds)
        if not runs:
            continue
        n = min(len(r["episode"]) for r in runs)
        ep = runs[0]["episode"][:n]
        key = "train_win" if exp == "cliff" else "greedy_win"
        w = np.stack([r[key][:n] for r in runs]) * 100
        m, lo, hi = w.mean(0), w.min(0), w.max(0)
        axes[0].plot(ep, m, color=c, lw=2.2, label=name)
        axes[0].fill_between(ep, lo, hi, color=c, alpha=0.15)
        if exp == "dyna":
            sec = np.stack([r["seconds"][:n] for r in runs]).mean(0)
            axes[1].plot(sec, m, color=c, lw=2.2, label=name)
        elif exp in ("cliff", "rules"):
            ret = np.stack([r["train_return"][:n] for r in runs]).mean(0)
            axes[1].plot(ep, ret, color=c, lw=2.0, label=name)
    axes[0].set_xlabel("training nights")
    axes[0].set_ylabel("win rate while exploring (%)" if exp == "cliff" else "greedy win rate (%)")
    axes[0].set_ylim(-3, 103)
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9, loc="lower right")
    if exp == "dyna":
        axes[1].set_xlabel("wall-clock seconds")
        axes[1].set_ylabel("greedy win rate (%)")
        axes[1].set_ylim(-3, 103)
    elif exp in ("cliff", "rules"):
        axes[1].set_xlabel("training nights")
        axes[1].set_ylabel("average return while training")
    fig.suptitle(f"PHASE 2  ·  {spec['title']}", color=TEXT, fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    out = os.path.join(HERE, "plots", f"phase2_{exp}.png")
    fig.savefig(out, dpi=130, facecolor=BG)
    plt.close(fig)
    return out


def first_hit(runs, thresh=0.9):
    """Nights until the greedy win rate first reaches `thresh` (mean over seeds)."""
    eps = []
    for r in runs:
        idx = np.flatnonzero(r["greedy_win"] >= thresh)
        eps.append(r["episode"][idx[0]] if len(idx) else np.nan)
    return np.nanmean(eps) if not np.all(np.isnan(eps)) else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("which", nargs="*", default=list(EXPERIMENTS))
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    a = p.parse_args()
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)

    jobs = [(exp, name, kw, seed, EXPERIMENTS[exp]["episodes"])
            for exp in a.which for name, kw in EXPERIMENTS[exp]["variants"] for seed in range(a.seeds)]
    print(f"{len(jobs)} training runs on {a.workers} workers...")
    t0 = time.time()
    results = []
    with Pool(a.workers) as pool:
        for exp, name, seed, secs, safety in pool.imap_unordered(run_one, jobs):
            results.append((exp, name, seed, secs, safety))
            print(f"  done {exp:8s} {name:28s} seed {seed}  ({secs:5.1f}s, total {time.time() - t0:6.0f}s)", flush=True)

    lines = ["# Phase 2 results", "", f"{a.seeds} seeds per variant. Greedy = no exploration, every guard start.", ""]
    for exp in a.which:
        spec = EXPERIMENTS[exp]
        plot(exp, spec, a.seeds)
        lines += [f"## {exp}: {spec['title']}", "", f"![{exp}](phase2_{exp}.png)", ""]
        if exp == "cliff":
            lines += ["| Variant | Win rate while exploring (last 10k) | Greedy win | Greedy steps | Close calls per night |",
                      "| --- | --- | --- | --- | --- |"]
        else:
            lines += ["| Variant | Nights to 90% greedy wins | Final greedy win | Final greedy steps |",
                      "| --- | --- | --- | --- |"]
        for name, _ in spec["variants"]:
            runs = load_runs(exp, name, a.seeds)
            if not runs:
                continue
            if exp == "cliff":
                saf = [r[4] for r in results if r[0] == exp and r[1] == name and r[4]]
                tw = np.mean([r["train_win"][-10:].mean() for r in runs])
                if saf:
                    s0 = saf[0]
                    lines.append(f"| {name} | {tw:.1%} | {s0['win']:.0%} | {s0['steps']:.1f} | {s0['close_calls']:.1f} |")
            else:
                hit = first_hit(runs)
                hit_s = f"{hit:,.0f}" if hit == hit else "never"
                fw = np.mean([r["greedy_win"][-1] for r in runs])
                fs = np.mean([r["greedy_steps"][-1] for r in runs])
                lines.append(f"| {name} | {hit_s} | {fw:.0%} | {fs:.1f} |")
        lines.append("")
    out = os.path.join(HERE, "plots", "phase2_results.md")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nall done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
