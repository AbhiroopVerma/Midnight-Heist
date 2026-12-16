"""
config.py: every knob in one place.

Map, guards, rewards, hyperparameters and colours. If you want to change how
the game plays or looks, this is the file to edit.
"""

# --------------------------------------------------------------------------
# The maps
# --------------------------------------------------------------------------
#  '#' wall         '.' floor          'S' skylight (thief spawn)
#  '$' the gold     'E' exit hatch     'P' statue on a plinth (blocks)
#  'C' column (blocks)                 'B' bookshelf (blocks)
#  'K' searchlight turret (blocks, rotates, sees like a guard)
#
# Coordinates everywhere are (x, y): x = column, y = row, (0,0) top-left.
#
# Per map:
#   zones      floor materials: (name, x0, y0, x1, y1) inclusive, first match wins
#   patrol     the guard's loop of waypoints (turning clockwise at corners), or None
#              for a guard that LEARNS (Phase 3)
#   hold       steps the searchlight holds each direction. 4*hold must divide the
#              patrol loop so the two stay in lockstep.
#   rugs       decorative rugs (x0, y0, x1, y1)
MAPS = {
    "gallery": dict(
        title="THE GRAND GALLERY",
        blurb="A columned hall patrolled end to end. The gold sits in a vault behind a searchlight.",
        layout="""
####################
#S.....#.....#....E#
#......#..PP.#.....#
###.####.....###.###
#..................#
#.CC.CC.CCCC.CC.CC.#
#..................#
###.####.....###.###
#......#..PP.#.....#
#......#.....#..K..#
#......#.....#.....#
#......#.....#..$..#
####################""",
        zones=[("marble", 1, 4, 18, 6), ("steel", 14, 8, 18, 11), ("parquet", 0, 0, 19, 12)],
        patrol=[(4, 4), (18, 4), (18, 6), (4, 6)],      # 36-step loop
        hold=3,                                          # 12-step searchlight cycle
        rugs=[(2, 9, 5, 10), (2, 1, 5, 2), (8, 9, 11, 10)],
        max_steps=150, episodes=60_000,
    ),
    "atrium": dict(
        title="THE ATRIUM",
        blurb="An open courtyard with a fountain. Hide behind the columns, cross when the guard turns.",
        layout="""
####################
#S..#..........#..E#
#...#..........#...#
#...#..........#...#
#.......C..C.......#
#...#....PP....#...#
#...#....PP....#...#
##.##..C....C..#...#
#...#..........#####
#.K.#..........#...#
#...#..............#
#.$.#..........#...#
####################""",
        zones=[("marble", 5, 1, 14, 11), ("steel", 1, 8, 3, 11), ("parquet", 0, 0, 19, 12)],
        patrol=[(6, 2), (13, 2), (13, 9), (6, 9)],      # 32-step loop around the fountain
        hold=2,                                          # 8-step searchlight cycle
        rugs=[(16, 9, 18, 11), (1, 1, 3, 2)],
        max_steps=150, episodes=60_000,
    ),
    "library": dict(
        title="THE LIBRARY",
        blurb="Bookshelves block the light. The guard walks the cross aisle; the gold is in the reading room.",
        layout="""
####################
#S................E#
#.BB.BB.BB.BB.BB.BB#
#.BB.BB.BB.BB.BB.BB#
#.BB.BB.BB.BB.BB.BB#
#..................#
#.BB.BB.BB.BB.BB.BB#
#.BB.BB.BB.BB.BB.BB#
#.BB.BB.BB.BB.BB.BB#
#..................#
######.######.######
#.........K........#
#.....$............#
####################""",
        zones=[("marble", 1, 11, 18, 12), ("carpet", 0, 0, 19, 10)],
        patrol=[(4, 9), (4, 5), (16, 5), (16, 9)],      # 36-step loop through the stacks
        hold=3,
        rugs=[(14, 11, 17, 12)],
        max_steps=150, episodes=80_000,
    ),
    "grand": dict(
        title="THE GRAND MUSEUM",
        blurb="Nine rooms, two guards, two searchlights, laser grids and three bonus jewels. Phase 4.",
        layout="""
##############################
#S.......#..........#.......E#
#........#......*...#........#
#...........P....P..#..C..C..#
#........#..........#........#
#........#..........#........#
####.#########..#########.####
#........#..........#........#
#.BB..BB.#..........#...a....#
#.BB..BB.....CPPC.......a....#
#.BB..BB.#..........#...a....#
#........#..........#........#
####.#########..#########.####
#........#..bbbbbb..#........#
#.....P..#.K......K.#........#
#............................#
#..*.....#....$.....#..P..*..#
#........#..........#........#
##############################""",
        zones=[("marble", 10, 1, 19, 11), ("steel", 10, 13, 19, 17), ("carpet", 1, 7, 8, 11),
               ("carpet", 1, 13, 8, 17), ("parquet", 0, 0, 29, 18)],
        patrols=[[(11, 8), (18, 8), (18, 10), (11, 10)],      # the rotunda: 22-step loop
                 [(22, 7), (27, 7), (27, 11), (22, 11)]],     # the east gallery: 22-step loop
        patrol_offsets=[0, 11],
        holds=[2, 3], search_offsets=[0, 5],                  # two vault searchlights
        lasers={"a": (8, 4, 0), "b": (6, 3, 1)},              # (period, steps on, offset)
        rugs=[(2, 2, 5, 3), (22, 13, 27, 14), (11, 2, 18, 4)],
        max_steps=250, episodes=0,
    ),
    "penthouse": dict(
        title="THE PENTHOUSE",
        blurb="Phase 3. No patrol route: this guard has a brain, and it's learning to hunt you.",
        layout="""
############
#S...#....E#
#....#.....#
#..P....P..#
#..........#
#..P....P..#
#.....#....#
#$....#....#
############""",
        zones=[("parquet", 0, 0, 11, 8)],
        patrol=None,                                     # the guard LEARNS
        hold=2,
        rugs=[(6, 3, 7, 5)],
        max_steps=80, episodes=0,
    ),
}
HEIST_MAPS = ["gallery", "atrium", "library"]       # small enough for a Q-table
BIG_MAPS = ["grand"]                                # Phase 4: features + linear Q
DEFAULT_MAP = "gallery"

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
R_GEM = 3.0                # bonus jewels: optional, worth a detour?
R_STEP = -0.01

# --------------------------------------------------------------------------
# Learning
# --------------------------------------------------------------------------
ALPHA = 0.1
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY_FRAC = 0.7       # epsilon hits EPS_END after 70% of episodes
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
