# MIDNIGHT HEIST

**A thief learns to rob a museum at midnight. Nobody tells it how.**

![Midnight Heist](assets/demo.gif)

A tabular Q-learning agent has to grab the gold and get out through the hatch without ever stepping
into the guard's flashlight. It learns to wait in the shadows, read the patrol and slip past at the
right moment, all from a reward of +10 for escaping and -10 for getting caught.

Built from scratch with `numpy` + `pygame`, while working through Sutton & Barto.

## Run it

```bash
pip install -r requirements.txt
python train.py            # ~10 seconds, 30,000 nights of practice
python watch.py            # watch the trained thief
```

More ways to watch:

```bash
python watch.py --random           # Phase 0: a thief with no brain
python watch.py --ghost            # ghost race: episode 250 vs 3,000 vs 30,000 on the same board
python watch.py --overlays LHP     # start with the brain overlays on
python watch.py --speed 3          # turbo
python watch.py --record gifs/my_heist.gif --episodes 2
python plots.py                    # learning curves -> plots/learning_curves.png
python -m pytest -q                # rule tests
```

| Key | Does |
| --- | --- |
| `SPACE` | pause |
| `1` `2` `3` | speed: 1x / 3x / turbo |
| `N` | next night |
| `H` | **value heatmap**: how good each tile looks to the thief right now (max Q) |
| `P` | **policy arrows**: what it would do from each tile |
| `V` | **visits**: where it walked during training |
| `L` | lit tiles: the guard's exact catch zone |
| `R` | start / stop recording a GIF into `gifs/` |
| `ESC` | quit |

## The game

```
##########
#S...#...#     S  skylight: the thief drops in on a rope
#.##.#.#.#
#........#     <- the guard patrols this corridor
#.#.##.#.#
#.#.$#.#.#     $  the gold, in a dead-end alcove
#...##...#
#.#....#.#
#...#...E#     E  exit hatch, locked until you hold the gold
##########
```

- **Guard:** walks the row-3 corridor. At the east end it looks South, at the west end it looks North
  (straight at the skylight). Its flashlight lights a 3-deep triangle (1, 3, 5 tiles wide), and walls block it.
- **Caught:** if you end a move in the light or on the guard's tile. Every route crosses the corridor,
  so the whole game is about timing.
- **Turn order:** thief moves, gold pickup, escape check, caught check, guard moves, caught check again.

## The RL part

| | |
| --- | --- |
| State | `(thief_x, thief_y, guard_x, guard_y, guard_dir, has_gold)` |
| Actions | up, down, left, right, wait |
| Rewards | escape +10, caught -10, gold +2, each step -0.01 |
| Agent | tabular Q-learning, alpha 0.1, gamma 0.99, epsilon 1.0 to 0.05 |
| Q-table | `np.zeros((10, 10, 10, 10, 4, 2, 5))`, 400k entries |

The guard starts each night at a random point of its 18-step patrol (17 valid starts), so the thief
can't memorise one timeline. Evaluation runs the greedy policy from every start, so the win rate
it reports is exact.

```
Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
```

## Files

```
config.py          map, rewards, hyperparameters, colours
env.py             HeistEnv: rules, vision cone, line of sight (no pygame)
guards.py          PatrolGuard
agents/tabular.py  QAgent: Q-learning / SARSA / Expected SARSA
train.py           headless training + greedy eval + checkpoints + CSV logs
watch.py           the game window: director, keys, recording
render.py          lighting, sprites, overlays, HUD
fx.py              easing, particles, stamps, light textures
plots.py           learning curves
tests/             rule tests
```

## Roadmap

- [x] Phase 0: museum, guard, rules, renderer
- [x] Phase 1: Q-learning thief
- [ ] Phase 2: SARSA vs Q-learning, Dyna-Q, reward shaping experiments
- [ ] Phase 3: the guard learns too (arms race, self-play)
- [ ] Phase 4: big map, linear function approximation (Ch 9)
- [ ] Phase 5: you vs the AI

Fonts: Anton and Fira Sans (SIL Open Font License, see `assets/fonts`).
