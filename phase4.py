"""
phase4.py: Phase 4. Swap the Q-table for 14 features and a linear brain.

    python phase4.py                 # everything: train, experiments, plots (~10 min)
    python phase4.py --quick         # 1 seed, fewer nights

Experiments
  speed     Gallery: Q-table vs linear. How many nights to learn the heist?
  big       Grand Museum (12 million table entries): linear vs table, same budget
  transfer  train on one museum, drop the brain into every other one, zero-shot
  ablation  what each idea buys: no compass, no lookahead, no 'fatal' feature
  weights   read the brain: what did it learn to care about?

Writes checkpoints/<map>_thief_linear.npz, checkpoints/universal_thief_linear.npz,
plots/phase4_*.png and plots/phase4_results.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from multiprocessing import Pool

import numpy as np

import config as cfg
from agents.linear import LinearAgent
from env import HeistEnv
from features import NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
ALL_MAPS = ["gallery", "atrium", "library", "grand"]
COMPASS = 0.5            # potential-based shaping, undiscounted (see README: why it works here)
GAMMA = 0.95
ALPHA = 0.01


def evaluate(agent, env, stride=1):
    """Greedy, from every (or every `stride`-th) start of the security cycle."""
    out = {"escape": 0, "caught": 0, "timeout": 0}
    steps, gems = [], 0
    agent.bind(env.museum)
    for st in env.starts()[::stride]:
        s = env.reset(st)
        done = False
        while not done:
            s, r, done, info = env.step(agent.act(s, greedy=True))
        out[info["outcome"]] += 1
        steps.append(env.steps)
        gems += bin(env.gems).count("1")
    n = sum(out.values())
    res = {k: v / n for k, v in out.items()}
    res["steps"] = float(np.mean(steps))
    res["jewels"] = gems / n
    return res


def train_linear(maps, episodes, seed=0, compass=COMPASS, gamma=GAMMA, alpha=ALPHA,
                 eval_every=100, eval_map=None, mask=None, quiet=True, tag=None):
    """Semi-gradient Q-learning with linear features. `maps`: one or more museums;
    each night picks one at random. `mask`: feature indices to switch off (ablation)."""
    rng = random.Random(seed)
    envs = {m: HeistEnv(m, seed=seed + i) for i, m in enumerate(maps)}
    for e in envs.values():
        e.shaping_k, e.shaping_gamma = compass, 1.0
    eval_env = HeistEnv(eval_map or maps[0], seed=seed + 99)
    agent = LinearAgent(alpha=alpha, gamma=gamma, seed=seed)
    if mask:
        import features as feat
        orig = feat.features

        def masked(m, s, _orig=orig):
            X = _orig(m, s)
            X[:, mask] = 0.0
            return X
        import agents.linear as lin
        lin.features = masked
    curve = []
    t0 = time.time()
    try:
        for ep in range(1, episodes + 1):
            env = envs[maps[rng.randrange(len(maps))]]
            agent.bind(env.museum)
            agent.eps = max(0.02, 0.3 * (1 - ep / (0.7 * episodes)))
            agent.alpha = alpha * (1 - 0.8 * ep / episodes)          # cool down slowly
            s = env.reset()
            a = agent.act(s)
            done = False
            while not done:
                s2, r, done, info = env.step(a)
                a2 = agent.act(s2)
                agent.update(s, a, r, s2, a2, done and info["outcome"] != "timeout")
                s, a = s2, a2
            if ep % eval_every == 0 or ep == episodes:
                ev = evaluate(agent, eval_env, stride=4 if eval_env.museum.L > 100 else 1)
                curve.append((ep, ev["escape"], round(time.time() - t0, 1)))
                if not quiet:
                    print(f"  {tag or maps} ep {ep:5d} win {ev['escape']:.0%} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        if mask:
            lin.features = orig
    return agent, curve


# --------------------------------------------------------------------------
# Jobs (each runs in its own process)
# --------------------------------------------------------------------------
def job(spec):
    kind, name, kw, seed = spec
    t0 = time.time()
    if kind == "table":
        return kind, name, seed, table_baseline(seed=seed, **kw), time.time() - t0
    ag, curve = train_linear(seed=seed, **kw)
    out = {"curve": curve, "w": ag.w.tolist()}
    if kind in ("transfer", "brain"):
        out["eval"] = {m: evaluate(ag, HeistEnv(m)) for m in ALL_MAPS}
    if kind == "brain" and seed == 0:
        os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
        fname = "universal" if len(kw["maps"]) > 1 else kw["maps"][0]
        ag.save(os.path.join(HERE, "checkpoints", f"{fname}_thief_linear.npz"),
                episode=kw["episodes"], trained_on=",".join(kw["maps"]))
    if kind == "ablation":
        out["eval"] = evaluate(ag, HeistEnv(kw["maps"][0]))
    return kind, name, seed, out, time.time() - t0


def table_baseline(map_name="grand", episodes=3000, seed=0, eval_every=500):
    """The Phase 1 Q-table on the Grand Museum with the same compass and budget."""
    from agents.tabular import QAgent, RouteEncoder
    from train import evaluate as tab_eval
    env = HeistEnv(map_name, seed=seed)
    env.shaping_k, env.shaping_gamma = COMPASS, 1.0
    ev = HeistEnv(map_name, seed=seed + 1)
    enc = RouteEncoder(env)
    ag = QAgent(enc, gamma=GAMMA, seed=seed)
    ag.Q = ag.Q.astype(np.float32)
    curve = []
    t0 = time.time()
    for ep in range(1, episodes + 1):
        ag.eps = max(0.05, 1.0 - ep / (0.7 * episodes))
        s = env.reset()
        a = ag.act(s)
        done = False
        while not done:
            s2, r, done, info = env.step(a)
            a2 = ag.act(s2)
            ag.update(s, a, r, s2, a2, done and info["outcome"] != "timeout")
            s, a = s2, a2
        if ep % eval_every == 0:
            curve.append((ep, tab_eval(ag, ev)["win"], round(time.time() - t0, 1)))
    return {"curve": curve, "entries": int(np.prod(enc.shape) * 5)}


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plots(res, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    BG, PANEL, TEXT, DIM, GRID = "#070a16", "#0e1326", "#e6e9f2", "#8a93b2", "#1e2645"
    plt.rcParams.update({"text.color": TEXT, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM})
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)

    def style(ax):
        ax.set_facecolor(PANEL)
        ax.grid(color=GRID, lw=0.8)
        for sp in ax.spines.values():
            sp.set_color(GRID)

    def band(ax, curves, color, label):
        n = min(len(c) for c in curves)
        x = np.array([p[0] for p in curves[0][:n]])
        y = np.array([[p[1] for p in c[:n]] for c in curves]) * 100
        ax.plot(x, y.mean(0), color=color, lw=2.3, label=label)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15)

    # ---- speed: table vs linear on the Gallery ----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    fig.patch.set_facecolor(BG)
    for ax in axes:
        style(ax)
    tab = []
    with open(os.path.join(HERE, "logs", "gallery_thief_q_seed0.csv")) as f:
        tab = [(int(r["episode"]), float(r["greedy_win"])) for r in csv.DictReader(f)]
    axes[0].plot([t[0] for t in tab], [100 * t[1] for t in tab], color="#ff6eb4", lw=2.3, label="Q-table (Phase 1)")
    band(axes[0], res["speed"]["linear"], "#4fc3f7", "linear, 14 features")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("training nights (log scale)")
    axes[0].set_ylabel("greedy win rate (%)")
    axes[0].set_title("THE GRAND GALLERY", color=TEXT, fontweight="bold", loc="left")
    axes[0].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="center right")
    axes[0].set_ylim(-3, 103)
    band(axes[1], res["big"]["linear"], "#4fc3f7", "linear, 14 features")
    if res["big"].get("table"):
        band(axes[1], res["big"]["table"], "#ff6eb4", f"Q-table ({res['big']['entries'] / 1e6:.0f}M entries)")
    axes[1].set_xlabel("training nights")
    axes[1].set_ylabel("greedy win rate (%)")
    axes[1].set_title("THE GRAND MUSEUM  (30 x 19, 2 guards, 2 searchlights, lasers)", color=TEXT, fontweight="bold", loc="left")
    axes[1].legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, loc="center right")
    axes[1].set_ylim(-3, 103)
    fig.suptitle("PHASE 4  ·  A table remembers every situation. Features generalise.",
                 color=TEXT, fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "phase4_speed.png"), dpi=130, facecolor=BG)
    plt.close(fig)

    # ---- transfer matrix -----------------------------------------------------
    rows = ALL_MAPS + ["universal"]
    M = np.array([[np.mean([r[m]["escape"] for r in res["transfer"][src]]) for m in ALL_MAPS] for src in rows]) * 100
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    fig.patch.set_facecolor(BG)
    cmap = LinearSegmentedColormap.from_list("heist", ["#ff4d6d", "#1a1f3a", "#3ddc97"])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            own = i < len(ALL_MAPS) and rows[i] == ALL_MAPS[j]
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", color="white",
                    fontweight="bold" if own else "normal", fontsize=13)
    titles = {m: cfg.MAPS[m]["title"].replace("THE ", "") for m in ALL_MAPS}
    ax.set_xticks(range(len(ALL_MAPS)), [titles[m] for m in ALL_MAPS], rotation=15)
    ax.set_yticks(range(len(rows)), [titles.get(r, "ALL FOUR (universal)") for r in rows])
    ax.set_xlabel("tested on (zero-shot unless it's the diagonal)")
    ax.set_ylabel("trained on")
    for sp in ax.spines.values():
        sp.set_color(GRID)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("greedy win rate (%)", color=DIM)
    fig.suptitle("PHASE 4  ·  Drop the brain into a museum it has never seen", color=TEXT,
                 fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "phase4_transfer.png"), dpi=130, facecolor=BG)
    plt.close(fig)

    # ---- weights ---------------------------------------------------------------
    w = np.mean([np.array(x) for x in res["weights"]], axis=0)
    order = np.argsort(w)
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(BG)
    style(ax)
    cols = ["#ff4d6d" if v < 0 else "#3ddc97" for v in w[order]]
    ax.barh([NAMES[i] for i in order], w[order], color=cols)
    ax.axvline(0, color=DIM, lw=1)
    ax.set_xlabel("weight  (how much this feature changes q)")
    fig.suptitle("PHASE 4  ·  The thief's whole brain: 14 numbers", color=TEXT, fontsize=14,
                 fontweight="bold", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "plots", "phase4_weights.png"), dpi=130, facecolor=BG)
    plt.close(fig)

    # ---- results table ----------------------------------------------------------
    def first(curves, th=0.9):
        hits = []
        for c in curves:
            h = [p[0] for p in c if p[1] >= th]
            hits.append(h[0] if h else np.nan)
        return np.nanmean(hits) if not np.all(np.isnan(hits)) else float("nan")

    lin_g = first(res["speed"]["linear"])
    tab_g = next((e for e, wv in tab if wv >= 0.9), float("nan"))
    lin_b = first(res["big"]["linear"])
    lines = ["# Phase 4 results: features instead of a table", "",
             f"{seeds} seed(s) per setting. Win rates are greedy, over every start of the security cycle.", "",
             "![speed](phase4_speed.png)", "",
             "| | Q-table | Linear (14 features) |", "| --- | --- | --- |",
             f"| Grand Gallery: nights to 90% wins | {tab_g:,.0f} | {lin_g:,.0f} |",
             f"| Grand Museum: nights to 90% wins | never ({res['big']['entries'] / 1e6:.0f}M entries, {res['big']['table_budget']:,} nights) | {lin_b:,.0f} |",
             f"| Brain size | 93k to 12M numbers | 14 numbers |", "",
             "![transfer](phase4_transfer.png)", "",
             "| Trained on | " + " | ".join(titles[m] for m in ALL_MAPS) + " |",
             "| --- |" + " --- |" * len(ALL_MAPS)]
    for i, r in enumerate(rows):
        lines.append(f"| {titles.get(r, 'ALL FOUR')} | " + " | ".join(f"{M[i, j]:.0f}%" for j in range(len(ALL_MAPS))) + " |")
    lines += ["", "## Ablation (Grand Museum)", "", "| Brain | Greedy win | Caught | Timeout | Jewels / night | Steps |",
              "| --- | --- | --- | --- | --- | --- |"]
    order = ["full brain", "no lookahead ('doomed' off)", "no 'fatal' feature", "no compass"]
    for name in sorted(res["ablation"], key=lambda n: order.index(n) if n in order else 9):
        evs = res["ablation"][name]
        e = {k: np.mean([x[k] for x in evs]) for k in ("escape", "caught", "timeout", "jewels", "steps")}
        lines.append(f"| {name} | {e['escape']:.0%} | {e['caught']:.0%} | {e['timeout']:.0%} | {e['jewels']:.2f} | {e['steps']:.0f} |")
    lines += ["", "![weights](phase4_weights.png)", "", "| Feature | Weight |", "| --- | --- |"]
    for i in np.argsort(-np.abs(w)):
        lines.append(f"| {NAMES[i]} | {w[i]:+.2f} |")
    with open(os.path.join(HERE, "plots", "phase4_results.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    a = p.parse_args()
    seeds = 1 if a.quick else 3
    big_n, small_n = (800, 600) if a.quick else (1500, 1200)
    table_n = 1500 if a.quick else 3000
    i_doom, i_fatal = NAMES.index("doomed"), NAMES.index("fatal")
    jobs = []
    for s in range(seeds):
        jobs.append(("speed", "gallery", dict(maps=["gallery"], episodes=small_n, eval_every=50), s))
        jobs.append(("big", "grand", dict(maps=["grand"], episodes=big_n, eval_every=100), s))
        for m in ALL_MAPS:
            n = big_n if m == "grand" else small_n
            jobs.append(("brain" if s == 0 else "transfer", m, dict(maps=[m], episodes=n, eval_every=n), s))
        jobs.append(("brain" if s == 0 else "transfer", "universal",
                     dict(maps=ALL_MAPS, episodes=2 * big_n, eval_every=2 * big_n, eval_map="grand"), s))
        for name, kw in (("no compass", dict(compass=0.0)), ("no lookahead ('doomed' off)", dict(mask=[i_doom])),
                         ("no 'fatal' feature", dict(mask=[i_fatal])), ("full brain", dict())):
            jobs.append(("ablation", name, dict(maps=["grand"], episodes=big_n, eval_every=big_n, **kw), s))
    jobs.append(("table", "grand", dict(episodes=table_n), 0))

    print(f"{len(jobs)} runs on {a.workers} workers...")
    res = {"speed": {"linear": []}, "big": {"linear": [], "table": []}, "transfer": {}, "ablation": {}, "weights": []}
    t0 = time.time()
    with Pool(a.workers) as pool:
        for kind, name, seed, out, secs in pool.imap_unordered(job, jobs):
            print(f"  done {kind:8s} {name:28s} seed {seed} ({secs:5.1f}s, {time.time() - t0:5.0f}s total)", flush=True)
            if kind == "speed":
                res["speed"]["linear"].append(out["curve"])
            elif kind == "big":
                res["big"]["linear"].append(out["curve"])
                res["weights"].append(out["w"])
            elif kind == "table":
                res["big"]["table"].append(out["curve"])
                res["big"]["entries"] = out["entries"]
                res["big"]["table_budget"] = table_n
            elif kind in ("transfer", "brain"):
                res["transfer"].setdefault(name, []).append(out["eval"])
            elif kind == "ablation":
                res["ablation"].setdefault(name, []).append(out["eval"])
    with open(os.path.join(HERE, "logs", "phase4_results.json"), "w") as f:
        json.dump(res, f)
    plots(res, seeds)
    print(f"\nall done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
