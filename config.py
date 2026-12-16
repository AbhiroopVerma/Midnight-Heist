"""
config.py: every knob in one place.

Map, rewards, hyperparameters and colours. If you want to change how the game
plays or looks, this is the file to edit.
"""

# --------------------------------------------------------------------------
# The museum
# --------------------------------------------------------------------------
# '#' wall   '.' floor   'S' skylight (thief spawn)   '$' gold   'E' exit
# Coordinates everywhere are (x, y) with x = column, y = row, (0,0) top-left.
MUSEUM = """
##########
#S...#...#
#.##.#.#.#
#........#
#.#.##.#.#
#.#.$#.#.#
#...##...#
#.#....#.#
#...#...E#
##########
""".strip("\n")

# Directions the guard can face. Index = direction id.
N, E, S, W = 0, 1, 2, 3
DIR_VEC = [(0, -1), (1, 0), (0, 1), (-1, 0)]
DIR_NAME = ["N", "E", "S", "W"]

# Thief actions:  0 up, 1 down, 2 left, 3 right, 4 wait
# Guard actions:  0 N,  1 S,    2 W,    3 E,     4 turn 90 deg clockwise
ACTION_VEC = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]
ACTION_TO_DIR = [N, S, W, E]          # which way you face after moving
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
MAX_STEPS = 100

# --------------------------------------------------------------------------
# Learning
# --------------------------------------------------------------------------
ALPHA = 0.1
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_FRAC = 0.7       # epsilon hits EPS_END after 70% of episodes
EPISODES = 30_000
EVAL_EVERY = 500
CHECKPOINT_AT = [250, 1000, 3000, 6000, 10_000, 20_000]
SEED = 0

# --------------------------------------------------------------------------
# Look and feel
# --------------------------------------------------------------------------
TILE = 72
SIDEBAR = 380
FPS = 60
FRAMES_PER_STEP = 10       # tween length at 1x speed

C = {
    "bg":           (7, 10, 22),
    "floor_a":      (30, 38, 62),
    "floor_b":      (34, 43, 70),
    "grout":        (22, 28, 48),
    "carpet":       (92, 26, 44),
    "carpet_edge":  (196, 154, 72),
    "wall_top":     (66, 77, 118),
    "wall_top_hi":  (92, 104, 152),
    "wall_face":    (36, 42, 68),
    "wall_face_lo": (24, 28, 48),
    "thief":        (79, 195, 247),
    "thief_body":   (22, 32, 56),
    "thief_hood":   (34, 50, 86),
    "guard":        (255, 92, 92),
    "guard_body":   (40, 44, 78),
    "guard_cap":    (24, 27, 50),
    "cone":         (255, 224, 102),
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
    "moon":         (150, 190, 255),
}
