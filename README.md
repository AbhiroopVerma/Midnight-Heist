# MIDNIGHT HEIST

**A thief learns to rob a museum at midnight. Nobody tells it how.**

![Midnight Heist](assets/demo.gif)

A tabular reinforcement-learning agent has to cross a guarded hall, slip past a rotating
vault searchlight, grab the gold and climb out the hatch without ever stepping into the light.
It learns all of it from +10 for escaping and -10 for getting caught. Three museums to rob, and
in Phase 3 the guard gets a brain too. In Phase 4 the Q-table is replaced by **14 numbers**, and the
thief robs the Grand Museum: two guards, two searchlights, laser grids and bonus jewels. In
Phase 5 **you** play against it.

Built from scratch with `numpy` + `pygame` while working through Sutton & Barto.

## Play it in your browser

**[midnight-heist.abhiroopverma.com](https://midnight-heist.abhiroopverma.com)**: no install, it's the same
Python game compiled to WebAssembly with [pygbag](https://github.com/pygame-web/pygbag). Desktop + keyboard
only. The first load fetches the Python runtime, so give it a few seconds, then click to start.

Every push to `main` rebuilds it (`.github/workflows/pages.yml`): the Action copies the code, fonts and the
7 trained brains into one folder, compiles it with `pygbag --build`, and publishes it to GitHub Pages.
The browser entry point is `web/main.py` (`play.py --web`: one fixed 1600x900 canvas, async game loop).

- **Any window shape:** the canvas keeps 16:9 and letterboxes (a CSS patch in the workflow, `object-fit: contain`).
- **Same speed on any laptop:** fixed timestep. The game logic always runs 60 ticks per real second; a slow
  browser just draws fewer of them. Measured ~13 fps on a GPU-less cloud browser and the timing still holds.
- **Hold an arrow to keep walking** (one tap = exactly one move).
- **`?debug`** (e.g. `midnight-heist.abhiroopverma.com/?debug`) puts fps / ticks / last key in the tab title.

## Run it

```bash
pip install -r requirements.txt
python play.py             # YOU vs THE AI: the Heist Tour, 5 museums, best of 5
python watch.py            # or just watch: trained brains are included
python train.py            # or train your own: about a minute, 60,000 nights of practice
```

More ways to watch:

```bash
python watch.py --map atrium       # other museums: gallery / atrium / library  (or press M in-game)
python watch.py --map grand        # Phase 4: the Grand Museum, run by a 14-number linear brain
python watch.py --linear --map library   # Phase 4 brain on a small museum
python phase4.py                   # Phase 4: train the linear brains + all experiments (~4 min)
python watch.py --arena            # Phase 3: replay the thief-vs-guard arms race, round by round
python arena.py                    # Phase 3: rerun the arms race (~5 min, writes plots/)
python watch.py --random           # Phase 0: a thief with no brain
python watch.py --ghost            # ghost race: the same brain after 5k, 40k and 60k nights
python experiments.py              # Phase 2: all experiments (~20 min, writes plots/)
python watch.py --duel             # Phase 2: Q-learning vs SARSA, both slipping 10% of the time
python watch.py --overlays LHP     # start with the brain overlays on
python watch.py --record gifs/my_heist.mp4 --episodes 2
python -m pytest -q                # rule tests
```

| Key | Does |
| --- | --- |
| `SPACE` | pause |
| `1` `2` `3` `4` | speed: 1x (cinematic) / 2x / 6x / turbo |
| `N` | next night |
| `M` | next museum |
| `H` | **value heatmap**: how good each tile looks to the thief right now (max Q) |
| `P` | **policy arrows**: what it would do from each tile |
| `V` | **visits**: where it walked during training |
| `L` | lit tiles: the exact catch zones (yellow = guard, red = searchlight) |
| `R` | start / stop recording a GIF into `gifs/` |
| `ESC` | quit |

The window sizes itself to your screen. Force a size with `--tile 48`.

## The museums

| Map | Feel | Thief learns in |
| --- | --- | --- |
| **The Grand Gallery** (`gallery`) | A columned hall patrolled end to end, gold in a searchlit vault | ~41k nights |
| **The Atrium** (`atrium`) | An open courtyard with a fountain: hide behind columns, cross when the guard turns | ~47k nights |
| **The Library** (`library`) | Bookshelf aisles block the light; the gold is in the reading room | ~53k nights |
| **The Penthouse** (`penthouse`) | Phase 3 only: no patrol route, the guard *learns* | arms race |
| **The Grand Museum** (`grand`) | Phase 4: 30 x 19, six rooms, 2 guards, 2 searchlights, 2 laser grids, 3 jewels | ~500 nights (linear) |

Train any of them with `python train.py --map library`. Maps are plain strings in `config.py`, so
adding your own is easy:

```
#  wall   .  floor   S  skylight (spawn)   $  gold   E  exit hatch
P  statue    C  column    B  bookshelf    K  searchlight turret
a b  laser grid tiles (on/off on a timer)     *  bonus jewel (+3)
```

The patrol is a list of waypoints. `HeistEnv` refuses a patrol that walks through a wall, or a
searchlight cycle that doesn't divide the loop.

- **Guard:** a flashlight cone 3 tiles deep (1, 3, 5 wide). Walls, columns and shelves block light.
- **Searchlight:** the same cone in red, in lockstep with the guard's loop.
- **Caught:** if you end a move in any light, on a live laser, or on the guard's tile.
- **Lasers:** each grid has a timer (period, steps on, offset). Off, you can walk right through.

Under the hood every scripted thing (patrols, searchlights, lasers) runs off one clock `w` that
loops every `L = lcm(all periods)` steps, so the state is `(thief, w, gold, jewels)` and "what's lit
at step w" is one precomputed lookup.

## The RL part

| | |
| --- | --- |
| State | `(thief_x, thief_y, guard position on its loop, has_gold)` (the searchlight is implied) |
| Actions | up, down, left, right, wait |
| Rewards | escape +10, caught -10, gold +2, each step -0.01 |
| Agent | tabular Q-learning, alpha 0.1, gamma 0.99, epsilon 1.0 to 0.05 |
| Starts | 36 (every point of the guard's loop), so greedy evaluation is exact |

A timeout is treated as *truncation* (keep bootstrapping), not a real ending.

## Phase 2: what changes what

Full write-up with plots: [`plots/phase2_results.md`](plots/phase2_results.md) (generated by `experiments.py`).

| Experiment | Result |
| --- | --- |
| **Cliff Walking, reproduced** (eps fixed at 0.1) | SARSA wins **82%** of nights while exploring, Q-learning only **41%**. Q-learning's greedy route has **8 close calls** per night; SARSA's has **0**. |
| **Dyna-Q** | 20 planning steps per real step: 90% wins in **12.7k** nights vs **19.7k**, and a shorter route (52 vs 75 steps). It costs more wall-clock time per night. |
| **Rewards** | Remove the +2 gold bonus and it **never** learns. The thief settles for hiding. A distance "compass" and optimistic init don't fix it either. |
| **Step cost** | At 0 per step, hiding forever is free, so it never leaves the skylight. 0.01 or 0.1 both work. |
| **Update rules** | Q, SARSA and Expected SARSA all reach 100%. SARSA's greedy route is the longest (91 steps). |

## Phase 3: the guard learns too

Full write-up: [`plots/phase3_results.md`](plots/phase3_results.md) (generated by `arena.py`).

Two Q-learners on the Penthouse, zero-sum, taking turns: the thief trains 10k nights against a frozen
guard, then the guard trains 10k nights against the frozen thief, for 12 rounds.

![arms race](plots/phase3_arms_race.png)

| | Naive (train vs latest) | League (train vs whole history) |
| --- | --- | --- |
| Swing per half-round (cycling) | **75%** | **29%** |
| Thief vs all *past* guards | 20% | **56%** |
| Fresh thief vs final guard | 74% | 96% |
| Fresh thief vs a random past guard each night | 54% | 58% |

- **Naive training cycles.** Every time the thief trains it wins ~95%; every time the guard trains, 0%.
  Each side learns a fixed trick that beats the other's fixed trick, then forgets everything older
  (the narrow diagonal in `plots/phase3_matrix.png`).
- **The league remembers.** Training against the whole history cuts the cycling to a third, and league
  thieves beat most older guards, not just the latest.
- **But a single greedy policy is always exploitable** in this game, even the league's. Fictitious play
  (and CFR) only promise the *average* strategy improves, and a mixture of past guards is the harder
  target. On this map the guard has the edge: the later guards stop every thief.

## Phase 4: 14 numbers instead of a table

![the Grand Museum](assets/phase4.gif)

Full write-up: [`plots/phase4_results.md`](plots/phase4_results.md) (generated by `phase4.py`).

A Q-table on the Grand Museum would need **12 million** entries (every tile x 264 clock ticks x gold x
jewels x 5 moves), and each one learned separately. Instead every move is described by 14 numbers
that mean the same thing on any map ("does this get me caught?", "is there a way out from there?",
"does it bring me closer?") and the brain is one weight per number:

```
q(s, a) = w · x(s, a)          w <- w + alpha * (r + gamma * max q(s', .) - q(s, a)) * x(s, a)
```

Semi-gradient Q-learning (S&B 9.3, 10.1): the gradient of a linear function is just `x`.

![speed](plots/phase4_speed.png)

| | Q-table | Linear, 14 features |
| --- | --- | --- |
| Grand Gallery: nights to 90% wins | 41,000 | 50 |
| Grand Museum: nights to 90% wins | never (3,000 tried) | ~500 |
| Zero-shot on museums it never saw | impossible | 68% to 100% (trained on one map), 100% (trained on all) |

What each idea buys (Grand Museum, 3 seeds):

| Brain | Wins | Caught | Jewels / night |
| --- | --- | --- | --- |
| full brain | **100%** | 0% | 1.07 |
| no 6-step lookahead (`doomed`) | 35% | 65% | 0.74 |
| no `fatal` feature | 0% | 100% | 0.47 |
| no compass (shaping) | 0% (times out every night) | 0% | 0 |

- **Features generalise.** Atrium-trained or Grand-trained weights rob every museum they've never seen.
  The Library-trained one doesn't quite (68% on the Grand): shelves taught it some habits that don't transfer.
- **"Not lit now" isn't enough.** With 2 guards + 2 searchlights you can step onto a safe tile that's a
  dead end two turns later. A 6-step survival lookahead (`doomed`) takes it from 35% to 100%.
- **Linear can't plan a detour.** With a plain "closer to a jewel" feature the thief collected **0 jewels**
  in every run: to detour, that weight must beat "closer to the gold", and TD settled it at 0.2. The fix
  was a better feature (the route counts a nearby jewel as worth 6 steps), not more training.
- **Compass shaping is essential here**, and it must be the *undiscounted* kind (`F = Phi(s') - Phi(s)`),
  or a linear brain learns that walking away from the goal pays.

![weights](plots/phase4_weights.png)

In the game the sidebar shows **WHY THAT MOVE**: the 4 features that pushed q up or down the most.

## Phase 5: you vs the AI

![you vs the AI](assets/phase5.gif)

```bash
python play.py                    # Heist Tour: one night in each museum, race the AI's ghost, Penthouse finale
python play.py --map grand        # best of 5 in one museum
python play.py --map penthouse    # you're the thief, vs the guard that learned to hunt (Phase 3)
python play.py --as guard         # you're the guard; the league thief tries to rob you
python play.py --easy --coach     # danger preview + coach on from the start
```

**The race.** Same night, same security, two thieves: you and the AI's ghost (pink). It's turn-based,
so every key you press, the ghost moves too. Heist score = **1000** for escaping **+ 250** per jewel
**- 5** per step, and busted = 0. Higher score takes the night.

**The finale** is the Penthouse, where the guard has a brain (Phase 3). The thief wins by getting out,
the guard by stopping it. With `--as guard` you swap seats.

**The AI grades every move you make** with its own Q-values, chess.com style. It's the advantage
`A(s, a) = q(s, a) - max q(s, ·)`:

| Rating | Means |
| --- | --- |
| BRILLIANT | the only move that keeps you alive (every other one is 4+ worse), and you found it |
| BEST | exactly what the AI would do |
| GOOD | within 0.5 of the AI's choice |
| RISKY | the AI thinks you gave away value |
| BLUNDER | the AI thinks that move gets you caught |

After each night you get an accuracy score ("89% like the AI").

| Key | Does |
| --- | --- |
| arrows / WASD | move; hold to keep walking (as guard: you face where you walk) |
| `SPACE` | wait (thief) / turn 90° (guard) |
| `C` | **danger preview** (easy mode): hatched tiles = lit after your next move |
| `Q` | **coach**: the AI's Q-values for *your* exact spot |
| `L` `H` `P` | lit tiles / value heatmap / policy arrows |
| `1` `2` `3` | speed |
| `N` | new match |
| `M` | mute (all sounds are synthesised in `sounds.py`, no audio files) |

Every real night goes into `logs/scores.csv`; the sidebar shows your all-time record vs the AI and your
best heist score per museum. `--autopilot 0.05` lets the AI's brain play your seat with 5% random moves.
That's how the demo video was made, and those nights are never saved to the record.

## Files

```
config.py          map, patrol, rewards, hyperparameters, colours
env.py             HeistEnv: rules, cones, line of sight, compass shaping (no pygame)
guards.py          PatrolGuard (waypoint loop), Searchlight, LearnedGuard
agents/tabular.py  QAgent: Q-learning / SARSA / Expected SARSA + route / full-state encoders
agents/dyna.py     Dyna-Q
train.py           headless training, exact greedy eval, checkpoints, CSV logs
experiments.py     Phase 2: multi-seed experiments + plots
arena.py           Phase 3: thief vs learning guard, naive vs league arms race
watch.py           the game window: director, ghost race, duel, recording
render.py          lighting, raycast beams, sprites, bloom, camera, HUD
art.py             bakes the museum: procedural floors, walls, paintings, statues
fx.py              easing, particles, stamps, light textures
phase4.py          Phase 4: linear brains, table vs linear, transfer, ablations + plots
features.py        Phase 4: the 14 features (incl. 6-step survival lookahead)
agents/linear.py   Phase 4: LinearAgent, semi-gradient Q-learning, explain()
play.py            Phase 5: you vs the AI (race, duel, guard seat, move ratings, coach)
match.py           Phase 5: heist score, best-of-5 match, scores.csv
sounds.py          Phase 5: synthesised sound effects (numpy -> pygame.mixer)
recorder.py        mp4 / GIF recording
plots.py           Phase 1 learning curves
tests/             rule tests
```

## Roadmap

- [x] Phase 0: museum, guard, rules, renderer
- [x] Phase 1: Q-learning thief
- [x] Phase 2: SARSA vs Q-learning, Dyna-Q, reward and step-cost experiments
- [x] Phase 3: the guard learns too (arms race, league, exploitability)
- [x] Three museums + the Penthouse arena
- [x] Phase 4: the Grand Museum (lasers, jewels, 2 guards), linear function approximation (Ch 9-10)
- [x] Phase 5: you vs the AI (Heist Tour, race the ghost, guard seat, move ratings, coach)

Fonts: Anton and Fira Sans (SIL Open Font License, see `assets/fonts`).
