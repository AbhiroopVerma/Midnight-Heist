"""
config.py: every knob in one place.

Map, guards, rewards, hyperparameters and colours. If you want to change how
the game plays or looks, this is the file to edit.
"""

# --------------------------------------------------------------------------
# The museum (20 x 13)
# --------------------------------------------------------------------------
#  '#' wall          '.' floor          'S' skylight (thief spawn)
#  '$' the gold      'E' exit hatch     'P' statue on a plinth (blocks)
#  'K' vault searchlight on a pedestal (blocks, rotates, sees like a guard)
#
# Coordinates everywhere are (x, y): x = column, y = row, (0,0) top-left.
MUSEUM = """
####################
#S.....#.....#....E#
#......#..PP.#.....#
###.####.....###.###
#..................#
#.##.##.####.##.##.#
#..................#
###.####.....###.###
#......#..PP.#.....#
#......#.....#..K..#
#......#.....#.....#
#......#.....#..$..#
####################
""".strip("\n")

# Floor materials, drawn by the renderer: (name, x0, y0, x1, y1) inclusive.
ZONES = [
    ("marble", 1, 4, 18, 6),          # the grand hall
    ("steel", 14, 8, 18, 11),         # the vault
    ("parquet", 0, 0, 19, 12),        # everything else: wooden galleries
]

# The guard walks this loop of waypoints forever (turning clockwise at corners).
# 14 + 2 + 14 + 2 moves + 4 corner turns = a 36-step loop.
PATROL = [(4, 4), (18, 4), (18, 6), (4, 6)]

# The vault searchlight turns N -> E -> S -> W, holding each direction this many steps.
# Its 12-step cycle divides the guard's 36-step loop, and they run in sync, so the
# guard's position on its loop tells you where the searchlight points too.
SEARCH_HOLD = 3

# Directions. Index = direction id.
N, E, S, W = 0, 1, 2, 3
DIR_VEC = [(0, -1), (1, 0), (0, 1), (-1, 0)]
DIR_NAME = ["N", "E", "S", "W"]

# Thief actions:  0 up, 1 down, 2 left, 3 right, 4 wait
# Guard actions:  0 N,  1 S,    2 W,    3 E,     4 turn 90 deg clockwise
ACTION_VEC = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]
ACTION_TO_DIR = [N, S, W, E]
THIEF_ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT"]
N_ACTIONS = 5
WAIT = 4
TURN = 4

# Vision cone: depth k (1..CONE_DEPTH) covers lateral offsets -(k-1)..(k-1)
CONE_DEPTH = 3

# --------------------------------------------------------------------------
# Rewards (thief). The guard's reward is the negative of this in Phase 3.
# --------------------------------------------------------------------------
R_ESCAPE = 10.0
R_CAUGHT = -10.0
R_GOLD = 2.0
R_STEP = -0.01
MAX_STEPS = 150

# --------------------------------------------------------------------------
# Learning
# --------------------------------------------------------------------------
ALPHA = 0.1
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_FRAC = 0.7       # epsilon hits EPS_END after 70% of episodes
EPISODES = 60_000
EVAL_EVERY = 1_000
CHECKPOINT_AT = [1_000, 5_000, 10_000, 20_000, 40_000]
SEED = 0

# --------------------------------------------------------------------------
# Look and feel
# --------------------------------------------------------------------------
TILE = "auto"              # pixels per tile, or "auto" to fit your screen
TILE_MAX = 64
SIDEBAR = 380
FPS = 60
# frames per env step for speed keys 1..4 (1 = cinematic, 4 = turbo)
SPEED_FRAMES = {1: 26, 2: 12, 3: 4, 4: 1}
OUTRO_FRAMES = {1: 200, 2: 130, 3: 70, 4: 40}

C = {
    "bg":           (6, 8, 18),
    "thief":        (79, 205, 255),
    "thief_body":   (22, 32, 56),
    "thief_hood":   (34, 50, 86),
    "guard":        (255, 92, 92),
    "guard_body":   (40, 44, 78),
    "guard_cap":    (24, 27, 50),
    "cone":         (255, 224, 102),
    "search":       (255, 70, 90),
    "gold":         (255, 201, 74),
    "gold_dark":    (178, 120, 20),
    "door_locked":  (214, 64, 64),
    "door_open":    (61, 220, 151),
    "danger":       (255, 159, 67),
    "text":         (230, 233, 242),
    "text_dim":     (138, 147, 178),
    "text_faint":   (84, 94, 128),
    "panel":        (12, 17, 34),
    "panel_line":   (36, 46, 80),
    "good":         (61, 220, 151),
    "bad":          (255, 92, 92),
    "meh":          (138, 147, 178),
    "moon":         (140, 180, 255),
}
