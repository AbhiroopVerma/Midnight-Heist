"""
arena.py: Phase 3, the arms race. The guard gets a brain.

    python arena.py                      # naive + league arms races, then all the plots (~5 min)
    python arena.py --rounds 20 --episodes 6000

How it works
  * Two Q-learners on the Penthouse map: a thief and a guard. Zero-sum: the
    guard's reward is exactly minus the thief's.
  * They take turns. In round k the thief trains for N nights against a FROZEN
    guard, then the guard trains for N nights against the frozen thief.
  * NAIVE: always train against the opponent's latest version.
    LEAGUE: each night, face a random version from the opponent's whole history
    (fictitious play, the same idea that makes CFR converge).
  * After every half-round both brains play greedily from every possible start:
    that's the exact win rate of that pair.

Writes
  checkpoints/penthouse_<mode>_{thief,guard}_r<NN>.npz   every generation
  logs/penthouse_<mode>_arms.csv                          the zig-zag
  plots/phase3_arms_race.png, phase3_matrix.png, phase3_results.md
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from multiprocessing import Pool

import numpy as np

import config as cfg
from agents.tabular import FullEncoder, QAgent
from env import HeistEnv

HERE = os.path.dirname(os.path.abspath(__file__))
MAP = "penthouse"


# --------------------------------------------------------------------------
# One night between two brains
# --------------------------------------------------------------------------
def play(env, thief, guard, learner=None, start=None, greedy=False, noise=0.05):
    """Run one night. `learner` is 'thief', 'guard' or None. The non-learner
    plays its frozen policy with a little noise (so the learner sees variety)."""
    s = env.reset(start)

    def pick(agent, who):
        if greedy:
            return agent.act(s_, greedy=True)
        if who == learner:
            return agent.act(s_)                         # its own epsilon
        if agent.rng.random() < noise:
            return agent.rng.randrange(cfg.N_ACTIONS)
        return agent.act(s_, greedy=True)

    s_ = s
    ta, ga = pick(thief, "thief"), pick(guard, "guard")
    done = False
    while not done:
        s2, r, done, info = env.step(ta, ga)
        s_ = s2
        ta2, ga2 = pick(thief, "thief"), pick(guard, "guard")
        terminal = done and info["outcome"] != "timeout"
        if learner == "thief":
            thief.update(s, ta, r, s2, ta2, terminal)
        elif learner == "guard":
            guard.update(s, ga, -r, s2, ga2, terminal)      # zero-sum
        s, ta, ga = s2, ta2, ga2
    return info["outcome"]


def evaluate(env, thief, guard):
    out = {"escape": 0, "caught": 0, "timeout": 0}
    for st in env.starts():
        out[play(env, thief, guard, start=st, greedy=True)] += 1
    n = sum(out.values())
    return {k: v / n for k, v in out.items()}


def snapshot(agent):
    clone = QAgent(agent.enc, eps=0.0, seed=0)
    clone.Q = agent.Q.copy()
    return clone


def train_phase(env, learner_agent, who, opponents, episodes, eps_hi=0.3, eps_lo=0.05):
    """`opponents` is a list of frozen brains; each night picks one at random."""
    rng = learner_agent.rng
    for ep in range(episodes):
        learner_agent.eps = eps_hi + (eps_lo - eps_hi) * ep / max(1, episodes - 1)
        opp = opponents[rng.randrange(len(opponents))]
        if who == "thief":
            play(env, learner_agent, opp, learner="thief")
        else:
            play(env, opp, learner_agent, learner="guard")


# --------------------------------------------------------------------------
# The arms race
# --------------------------------------------------------------------------
def arms_race(mode="naive", rounds=16, episodes=4000, seed=0, quiet=False):
    env = HeistEnv(MAP, seed=seed)
    enc = FullEncoder(env)
    thief = QAgent(enc, seed=seed, rule="q")
    guard = QAgent(enc, seed=seed + 100, rule="q")
    thieves, guards = [], [snapshot(guard)]            # generation 0 guard = untrained (random)
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    log_path = os.path.join(HERE, "logs", f"{MAP}_{mode}_arms.csv")
    rows = []
    t0 = time.time()
    for r in range(1, rounds + 1):
        # ---- thief's turn ----
        opps = guards if mode == "league" else guards[-1:]
        train_phase(env, thief, "thief", opps, episodes)
        thieves.append(snapshot(thief))
        ev = evaluate(env, thief, guard)
        rows.append([r, "thief", ev["escape"], ev["caught"], ev["timeout"]])
        # ---- guard's turn ----
        opps = thieves if mode == "league" else thieves[-1:]
        train_phase(env, guard, "guard", opps, episodes)
        guards.append(snapshot(guard))
        ev2 = evaluate(env, thief, guard)
        rows.append([r, "guard", ev2["escape"], ev2["caught"], ev2["timeout"]])
        thief.save(os.path.join(HERE, "checkpoints", f"{MAP}_{mode}_thief_r{r:02d}.npz"), episode=r)
        guard.save(os.path.join(HERE, "checkpoints", f"{MAP}_{mode}_guard_r{r:02d}.npz"), episode=r)
        if not quiet:
            print(f"[{mode:6s}] round {r:2d} | after thief trains: thief wins {ev['escape']:5.1%} | "
                  f"after guard trains: thief wins {ev2['escape']:5.1%} | {time.time() - t0:5.0f}s", flush=True)
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "trained", "thief_win", "caught", "timeout"])
        w.writerows(rows)
    thief.save(os.path.join(HERE, "checkpoints", f"{MAP}_{mode}_thief_final.npz"), episode=rounds)
    guard.save(os.path.join(HERE, "checkpoints", f"{MAP}_{mode}_guard_final.npz"), episode=rounds)

    # ---- every thief generation vs every guard generation ----
    gens_t, gens_g = thieves, guards[1:]
    matrix = np.zeros((len(gens_t), len(gens_g)))
    for i, th in enumerate(gens_t):
        for j, gu in enumerate(gens_g):
            matrix[i, j] = evaluate(env, th, gu)["escape"]
    np.save(os.path.join(HERE, "logs", f"{MAP}_{mode}_matrix.npy"), matrix)

    # ---- exploitability: how badly can a FRESH thief beat the final guard? ----
    fresh = QAgent(enc, seed=seed + 7)
    train_phase(env, fresh, "thief", [snapshot(guard)], episodes * 4, eps_hi=0.5)
    exploit_t = evaluate(env, fresh, guard)["escape"]
    fresh_m = QAgent(enc, seed=seed + 8)                   # vs the AVERAGE guard (a random past one each night)
    train_phase(env, fresh_m, "thief", guards[1:], episodes * 4, eps_hi=0.5)
    exploit_mix = float(np.mean([evaluate(env, fresh_m, g)["escape"] for g in guards[1:]]))
    fresh_g = QAgent(enc, seed=seed + 9)
    train_phase(env, fresh_g, "guard", [snapshot(thief)], episodes * 4, eps_hi=0.5)
    exploit_g = 1 - evaluate(env, thief, fresh_g)["escape"]
    if not quiet:
        print(f"[{mode:6s}] exploitability: a fresh thief beats the final guard {exploit_t:.1%}, "
              f"a fresh guard stops the final thief {exploit_g:.1%}  ({time.time() - t0:.0f}s total)", flush=True)
    out = {"mode": mode, "rows": rows, "matrix": matrix, "exploit_thief": exploit_t,
           "exploit_mix": exploit_mix, "exploit_guard": exploit_g}
    import json
    with open(os.path.join(HERE, "logs", f"{MAP}_{mode}_exploit.json"), "w") as f:
        json.dump({k: v for k, v in out.items() if k.startswith("exploit")}, f)
    return out


def _run(args):
    return arms_race(*args)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def make_plots(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    BG, PANEL, TEXT, DIM, GRID = "#070a16", "#0e1326", "#e6e9f2", "#8a93b2", "#1e2645"
    plt.rcParams.update({"text.color": TEXT, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM})
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    cols = {"naive": "#ff6eb4", "league": "#4fc3f7"}

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.grid(color=GRID, lw=0.8)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    for res in results:
        xs = [r[0] - 0.5 if r[1] == "thief" else r[0] for r in res["rows"]]
        ys = [100 * r[2] for r in res["rows"]]
        ax.plot(xs, ys, color=cols[res["mode"]], lw=2.2, marker="o", ms=4,
                label=f"{res['mode']}: train vs {'the latest opponent' if res['mode'] == 'naive' else 'the whole history'}")
    ax.set_xlabel("round  (each round: thief trains, then guard trains)")
    ax.set_ylabel("thief win rate, greedy vs greedy (%)")
    ax.set_ylim(-3, 103)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.suptitle("PHASE 3  ·  The arms race: every time one side learns, the other answers",
                 color=TEXT, fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "phase3_arms_race.png"), dpi=130, facecolor=BG)
    plt.close(fig)

    cmap = LinearSegmentedColormap.from_list("heist", ["#ff4d6d", "#1a1f3a", "#3ddc97"])
    fig, axes = plt.subplots(1, len(results), figsize=(6.4 * len(results), 5.6))
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(BG)
    for ax, res in zip(axes, results):
        m = res["matrix"] * 100
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=100, origin="lower")
        ax.set_title(f"{res['mode'].upper()}", color=TEXT, fontsize=12, fontweight="bold")
        ax.set_xlabel("guard generation")
        ax.set_ylabel("thief generation")
        n = m.shape[0]
        ticks = list(range(0, n, max(1, n // 8)))
        ax.set_xticks(ticks, [str(t + 1) for t in ticks])
        ax.set_yticks(ticks, [str(t + 1) for t in ticks])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.025, pad=0.02)
    cb.set_label("thief win rate (%)", color=DIM)
    cb.ax.yaxis.set_tick_params(color=DIM)
    fig.suptitle("PHASE 3  ·  Every thief generation vs every guard generation",
                 color=TEXT, fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.savefig(os.path.join(HERE, "plots", "phase3_matrix.png"), dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    lines = ["# Phase 3 results: the arms race", "",
             f"Map: {cfg.MAPS[MAP]['title']}. Two tabular Q-learners, zero-sum, taking turns.", "",
             "![arms race](phase3_arms_race.png)", "", "![matrix](phase3_matrix.png)", "",
             "| Mode | Swing per half-round | Thief vs all PAST guards | Fresh thief vs final guard | Fresh thief vs guard mixture | Fresh guard vs final thief (catch rate) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for res in results:
        w = np.array([r[2] for r in res["rows"]])
        swing = np.mean(np.abs(np.diff(w))) if len(w) > 1 else 0
        m = res["matrix"]
        past = [m[i, j] for i in range(m.shape[0]) for j in range(m.shape[1]) if j < i]
        lines.append(f"| {res['mode']} | {swing:.0%} | {np.mean(past):.0%} | {res['exploit_thief']:.0%} | "
                     f"{res.get('exploit_mix', float('nan')):.0%} | {res['exploit_guard']:.0%} |")
    lines += ["", "- *Swing*: how far the win rate jumps each time one side trains. Big swing = cycling.",
              "- *Thief vs all past guards*: thief generation k against guard generations 1..k-1. "
              "Does it remember old tricks, or only beat the guard it just trained on?",
              "- *Fresh X vs final Y*: train a brand-new brain against a frozen opponent. "
              "High = that opponent was easy to exploit.",
              "- *Guard mixture*: each night the guard is a random generation from the whole history "
              "(the 'average strategy' that fictitious play / CFR actually converge on)."]
    out = os.path.join(HERE, "plots", "phase3_results.md")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def replot():
    """Rebuild plots + results from logs/ without retraining."""
    import json
    results = []
    for mode in ("naive", "league"):
        with open(os.path.join(HERE, "logs", f"{MAP}_{mode}_arms.csv")) as f:
            rows = [[int(r["round"]), r["trained"], float(r["thief_win"]), float(r["caught"]), float(r["timeout"])]
                    for r in csv.DictReader(f)]
        res = {"mode": mode, "rows": rows, "matrix": np.load(os.path.join(HERE, "logs", f"{MAP}_{mode}_matrix.npy"))}
        with open(os.path.join(HERE, "logs", f"{MAP}_{mode}_exploit.json")) as f:
            res.update(json.load(f))
        results.append(res)
    make_plots(results)


def main():
    p = argparse.ArgumentParser(description="Phase 3: the guard learns too")
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--episodes", type=int, default=4000, help="nights per side per round")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--replot", action="store_true", help="only rebuild plots from logs/")
    a = p.parse_args()
    if a.replot:
        return replot()
    jobs = [("naive", a.rounds, a.episodes, a.seed, False), ("league", a.rounds, a.episodes, a.seed, False)]
    with Pool(2) as pool:
        results = pool.map(_run, jobs)
    make_plots(results)


if __name__ == "__main__":
    main()
