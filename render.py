"""
render.py: draws Midnight Heist. Reads env snapshots, never changes the game.

Frame recipe (in this order, every frame):
  1. pre-baked museum (floor, carpet, walls, paintings, shadows)
  2. dynamic props (hatch, pedestal, gem, rope, footprints)
  3. characters (shadows, thief/ghosts, guard)
  4. DARKNESS: fill the board with night, then carve holes where lights are
     (moonlight, gold glow, hatch lamp, thief glow, the guard's raycast flashlight)
  5. add coloured light on top (BLEND_ADD), dust motes, sparks
  6. overlays (lit tiles, value heatmap, policy arrows, visits), labels, rings
  7. vignette, flashes, stamps, floating text, fades
  8. sidebar HUD
"""
from __future__ import annotations

import math
import random

import numpy as np
import pygame
import pygame.gfxdraw as gfx

import config as cfg
import fx
from fx import ease_out_back, ease_out_cubic, lerp, lerp_angle, lerp_color, smoothstep

C = cfg.C
T = cfg.TILE
DIR_ANGLE = [math.atan2(dy, dx) for dx, dy in cfg.DIR_VEC]       # screen radians
AMBIENT = 150                                                    # night darkness (0-255)
CONE_RANGE = 3.65 * T
CONE_HALF = math.radians(35)

PLASMA = [(13, 8, 135), (126, 3, 168), (204, 71, 120), (248, 149, 64), (240, 249, 33)]
MAGMA = [(0, 0, 4), (81, 18, 124), (183, 55, 121), (252, 137, 97), (252, 253, 191)]


def cmap(stops, t):
    t = max(0.0, min(1.0, t)) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return lerp_color(stops[i], stops[i + 1], t - i)


def center(tile):
    return (tile[0] * T + T / 2, tile[1] * T + T / 2)


def aa_circle(surf, color, c, r, fill=True):
    x, y, r = int(round(c[0])), int(round(c[1])), int(round(r))
    if fill:
        gfx.filled_circle(surf, x, y, r, color)
    gfx.aacircle(surf, x, y, r, color)


def aa_poly(surf, color, pts):
    pts = [(int(round(x)), int(round(y))) for x, y in pts]
    gfx.filled_polygon(surf, pts, color)
    gfx.aapolygon(surf, pts, color)


def thick_line(surf, color, a, b, w):
    """Antialiased thick line as a polygon."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy) or 1
    nx, ny = -dy / L * w / 2, dx / L * w / 2
    aa_poly(surf, color, [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)])


# ==========================================================================
# Character sprites: drawn at 3x and smooth-scaled down (free antialiasing),
# cached per facing angle so rotating characters cost almost nothing.
# ==========================================================================
SPR = 112           # sprite canvas size
SC = SPR // 2       # sprite centre
SS = 3              # supersampling factor
_sprite_cache: dict = {}


def _capsule(surf, color, a, b, r):
    pygame.draw.circle(surf, color, a, r)
    pygame.draw.circle(surf, color, b, r)
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy) or 1
    nx, ny = -dy / L * r, dx / L * r
    pygame.draw.polygon(surf, color, [(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                                      (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)])


def _crescent(surf, color, c, f_ang, r_out, r_in, half_deg):
    pts = []
    n = 16
    for i in range(n + 1):
        a = f_ang + math.radians(-half_deg + 2 * half_deg * i / n)
        pts.append((c[0] + math.cos(a) * r_out, c[1] + math.sin(a) * r_out))
    for i in range(n, -1, -1):
        a = f_ang + math.radians(-half_deg + 2 * half_deg * i / n)
        pts.append((c[0] + math.cos(a) * r_in, c[1] + math.sin(a) * r_in))
    pygame.draw.polygon(surf, color, pts)


def _frame(ang):
    f = (math.cos(ang), math.sin(ang))
    sd = (-f[1], f[0])
    c = SC * SS

    def at(fw, sw):
        return (c + (f[0] * fw + sd[0] * sw) * SS, c + (f[1] * fw + sd[1] * sw) * SS)
    return at


def _quant(ang):
    q = int(round(ang / math.tau * 96)) % 96
    return q, q / 96 * math.tau


def thief_sprite(ang, has_gold, tint=None, frame=0):
    q, ang = _quant(ang)
    key = ("thief", q, has_gold, tint)
    if key in _sprite_cache:
        return _sprite_cache[key]
    rim = tint or C["thief"]
    big = pygame.Surface((SPR * SS, SPR * SS), pygame.SRCALPHA)
    at = _frame(ang)
    R = lambda v: v * SS                                  # noqa: E731
    if has_gold:                                          # the loot sack on its back
        pygame.draw.circle(big, (120, 84, 24), at(-18, 0), R(13.5))
        pygame.draw.circle(big, (206, 160, 62), at(-18, 0), R(12))
        pygame.draw.circle(big, (240, 200, 104), at(-20, -3), R(6))
        pygame.draw.circle(big, (150, 108, 40), at(-8, 0), R(4))
        dollar = fx.text("ui_bold", 13 * SS, "$", (110, 74, 18))
        p = at(-18, 0)
        big.blit(dollar, (p[0] - dollar.get_width() / 2, p[1] - dollar.get_height() / 2))
    for side in (-1, 1):                                  # gloved hands, reaching forward
        _capsule(big, rim, at(2, side * 15), at(13, side * 17), R(7.5))
        _capsule(big, (52, 64, 104), at(2, side * 15), at(13, side * 17), R(5.5))
    _capsule(big, rim, at(-3, -9), at(-3, 9), R(15.5))    # shoulders: glowing rim
    _capsule(big, (28, 33, 58), at(-3, -9), at(-3, 9), R(13))
    for off in (-9, -2):                                  # burglar stripes
        pygame.draw.line(big, (74, 86, 128), at(off, -18), at(off, 18), R(3))
    pygame.draw.circle(big, (16, 19, 34), at(3, 0), R(12.5))       # beanie
    pygame.draw.circle(big, (40, 46, 74), at(0, -4), R(4))         # beanie highlight
    _crescent(big, rim, at(3, 0), ang, R(12.6), R(7.2), 78)        # the mask
    for side in (-1, 1):
        pygame.draw.circle(big, (255, 255, 255), at(10, side * 4.6), R(2.7))
        pygame.draw.circle(big, (10, 12, 24), at(11.2, side * 4.6), R(1.3))
    spr = pygame.transform.smoothscale(big, (SPR, SPR))
    _sprite_cache[key] = spr
    return spr


def guard_sprite(ang, frame=0):
    q, ang = _quant(ang)
    key = ("guard", q)
    if key in _sprite_cache:
        return _sprite_cache[key]
    big = pygame.Surface((SPR * SS, SPR * SS), pygame.SRCALPHA)
    at = _frame(ang)
    R = lambda v: v * SS                                  # noqa: E731
    red = C["guard"]
    pygame.draw.circle(big, red, at(4, -19), R(9))         # free hand
    pygame.draw.circle(big, (52, 58, 104), at(4, -19), R(7))
    _capsule(big, red, at(2, 16), at(18, 16), R(8))        # torch arm
    _capsule(big, (52, 58, 104), at(2, 16), at(18, 16), R(6))
    _capsule(big, (96, 102, 132), at(16, 16), at(31, 16), R(4.5))  # torch
    _capsule(big, (168, 174, 198), at(30, 16), at(35, 16), R(6))
    pygame.draw.circle(big, (255, 246, 200), at(36.5, 16), R(4.2))
    _capsule(big, red, at(-2, -12), at(-2, 12), R(17.5))   # shoulders
    _capsule(big, (40, 46, 88), at(-2, -12), at(-2, 12), R(15))
    for side in (-1, 1):                                  # gold epaulettes
        _capsule(big, (214, 168, 70), at(-5, side * 20), at(1, side * 20), R(3))
    pygame.draw.circle(big, (255, 214, 90), at(7, -9), R(3.2))      # badge
    _crescent(big, (12, 14, 28), at(2, 0), ang, R(18), R(11), 72)   # cap brim
    pygame.draw.circle(big, (26, 30, 60), at(2, 0), R(13))         # cap
    pygame.draw.circle(big, red, at(2, 0), R(13), R(2))
    pygame.draw.circle(big, (255, 214, 90), at(10, 0), R(2.8))      # cap badge
    pygame.draw.circle(big, (54, 60, 100), at(-1, -4), R(4))        # cap highlight
    spr = pygame.transform.smoothscale(big, (SPR, SPR))
    _sprite_cache[key] = spr
    return spr


def draw_gem(surf, cx, cy, scale=1.0, alpha=255):
    k = scale
    pts = [(-13, -4), (-7, -12), (7, -12), (13, -4), (0, 13)]
    P = [(cx + x * k, cy + y * k) for x, y in pts]
    aa_poly(surf, (*C["gold_dark"], alpha), P)
    aa_poly(surf, (*C["gold"], alpha), [P[0], P[1], P[2], P[3], (cx, cy + 10 * k)])
    aa_poly(surf, (255, 236, 160, alpha), [P[1], (cx, cy - 12 * k), (cx - 3 * k, cy - 4 * k), P[0]])
    aa_poly(surf, (*C["gold_dark"], alpha), [P[3], P[4], (cx + 3 * k, cy - 4 * k)])
    pygame.draw.aaline(surf, (255, 246, 200), P[0], P[3])


# ==========================================================================
# Views: what the renderer remembers between frames
# ==========================================================================
class ThiefView:
    def __init__(self, tile, tint=None, label=None, alpha=255, main=True):
        self.p0 = self.p1 = center(tile)
        self.a0 = self.a1 = DIR_ANGLE[cfg.S]
        self.tint, self.label, self.alpha, self.main = tint, label, alpha, main
        self.has_gold = False
        self.bump = None              # direction vector if it bumped a wall this step
        self.waiting = False
        self.outcome = None           # 'caught' | 'escape' | 'timeout'
        self.end_age = 0              # frames since it finished
        self.outcome_step = 0
        self.arrived = True
        self.gold_now = False         # picked the gold this step (fires on arrival)


class GuardView:
    def __init__(self, tile, d):
        self.p0 = self.p1 = center(tile)
        self.a0 = self.a1 = DIR_ANGLE[d]
        self.d1 = d
        self.cone0 = self.cone1 = frozenset()


# ==========================================================================
# The renderer
# ==========================================================================
class Renderer:
    def __init__(self, museum, title_sub="PHASE 1  ·  Q-LEARNING THIEF"):
        pygame.init()
        self.m = museum
        self.bw, self.bh = museum.w * T, museum.h * T
        self.W, self.H = self.bw + cfg.SIDEBAR, self.bh
        self.screen = pygame.display.set_mode((self.W, self.H))
        pygame.display.set_caption("Midnight Heist")
        self.board = pygame.Surface((self.bw, self.bh)).convert()
        self.dark = pygame.Surface((self.bw, self.bh), pygame.SRCALPHA)
        self.title_sub = title_sub
        self.frame = 0
        self.fx = fx.FX()
        self.overlays = {"L"}
        self.Q = None
        self.visits = None
        self.curve = []
        self.curve_mark = None

        rng = random.Random(7)
        self.bg = self._bake_background(rng)
        self.side_bg = self._bake_sidebar()
        self.vignette = fx.vignette(self.bw, self.bh, 185)
        self.red_vig = fx.vignette(self.bw, self.bh, 230, (200, 20, 40))
        self.shadow = self._bake_shadow()
        self.hatch_closed, self.hatch_open = self._bake_hatch()
        self.pedestal = self._bake_pedestal()
        self.footprint = self._bake_footprint()
        self.lit_marker = self._bake_lit_marker()

        # light textures
        self.L_cone = fx.radial_light(int(CONE_RANGE), (255, 214, 130), peak=0.97, power=0.75, add=0.62)
        self.L_thief = fx.radial_light(int(1.35 * T), C["thief"], peak=0.62, power=1.5, add=0.35)
        self.L_ghost = fx.radial_light(int(1.0 * T), C["thief"], peak=0.30, power=1.6, add=0.25)
        self.L_guard = fx.radial_light(int(0.9 * T), (255, 200, 150), peak=0.40, power=1.6, add=0.25)
        self.L_gold = fx.radial_light(int(1.55 * T), C["gold"], peak=0.70, power=1.5, add=0.30)
        self.L_red = fx.radial_light(int(0.95 * T), C["door_locked"], peak=0.60, power=1.5, add=0.70)
        self.L_green = fx.radial_light(int(1.6 * T), C["door_open"], peak=0.95, power=1.3, add=0.75)
        self.L_moon = self._bake_moonlight()
        self.L_flash = fx.radial_light(int(2.6 * T), (255, 255, 255), peak=1.0, power=1.2, add=0.9)
        self._cone_cache_key = None
        self._cone_poly = None

        self.new_episode([self.m.spawn], [None])

    # ======================================================================
    # Baking (done once)
    # ======================================================================
    def _bake_background(self, rng):
        bg = pygame.Surface((self.bw, self.bh)).convert()
        bg.fill(C["bg"])
        walls = self.m.walls
        F = 22                                                       # wall front-face height

        def is_wall(x, y):
            return (x, y) in walls or not (0 <= x < self.m.w and 0 <= y < self.m.h)

        # ---- floor: marble checker with veins and grout ----
        for (x, y) in self.m.floor:
            r = pygame.Rect(x * T, y * T, T, T)
            base = C["floor_a"] if (x + y) % 2 == 0 else C["floor_b"]
            j = rng.randint(-3, 3)
            bg.fill(tuple(max(0, min(255, v + j)) for v in base), r)
            vein = pygame.Surface((T, T), pygame.SRCALPHA)
            for _ in range(2):
                pts = [(rng.uniform(0, T), rng.uniform(0, T))]
                for _ in range(3):
                    px, py = pts[-1]
                    pts.append((px + rng.uniform(-22, 22), py + rng.uniform(-22, 22)))
                pygame.draw.lines(vein, (255, 255, 255, 14), False, pts, 1)
            bg.blit(vein, r.topleft)
            pygame.draw.rect(bg, C["grout"], r, 1)

        # ---- the red carpet along the guard's corridor ----
        cy = 3
        xs = [x for x in range(self.m.w) if (x, cy) not in walls]
        x0, x1 = min(xs) * T + 6, (max(xs) + 1) * T - 6
        car = pygame.Rect(x0, cy * T + 12, x1 - x0, T - 24)
        pygame.draw.rect(bg, C["carpet"], car, border_radius=3)
        pygame.draw.rect(bg, (60, 14, 28), car, 2, border_radius=3)
        inner = car.inflate(-10, -10)
        pygame.draw.rect(bg, C["carpet_edge"], inner, 1)
        for x in xs:
            cx_, cy_ = x * T + T // 2, cy * T + T // 2
            d = 9
            pygame.draw.polygon(bg, (150, 60, 70), [(cx_, cy_ - d), (cx_ + d, cy_), (cx_, cy_ + d), (cx_ - d, cy_)], 1)
            pygame.draw.circle(bg, (176, 120, 70), (cx_, cy_), 2)

        # ---- ambient occlusion on floor next to walls ----
        for (x, y) in self.m.floor:
            if is_wall(x, y - 1):
                self._grad_strip(bg, x * T, y * T, T, 22, "down", 120)
            if is_wall(x - 1, y):
                self._grad_strip(bg, x * T, y * T, 12, T, "right", 70)
            if is_wall(x + 1, y):
                self._grad_strip(bg, x * T + T - 12, y * T, 12, T, "left", 70)

        # ---- walls: 2.5D blocks with a lit top and a front face ----
        palette = [(140, 60, 70), (60, 90, 140), (70, 120, 90), (170, 130, 60), (110, 70, 130), (40, 110, 120)]
        for (x, y) in sorted(walls, key=lambda p: p[1]):
            face = not is_wall(x, y + 1)
            top_h = T - F if face else T
            top = pygame.Rect(x * T, y * T, T, top_h)
            bg.fill(C["wall_top"], top)
            for _ in range(6):                                       # stone speckle
                px, py = rng.randint(top.left, top.right - 3), rng.randint(top.top, max(top.top, top.bottom - 3))
                pygame.draw.rect(bg, (74, 86, 130), (px, py, 2, 2))
            if not is_wall(x, y - 1):
                pygame.draw.line(bg, C["wall_top_hi"], (top.left, top.top), (top.right - 1, top.top), 3)
            if not is_wall(x - 1, y):
                pygame.draw.line(bg, C["wall_top_hi"], (top.left, top.top), (top.left, top.bottom - 1), 2)
            if not is_wall(x + 1, y):
                pygame.draw.line(bg, (48, 56, 90), (top.right - 1, top.top), (top.right - 1, top.bottom - 1), 2)
            if face:
                fr = pygame.Rect(x * T, y * T + T - F, T, F)
                for i in range(F):
                    col = lerp_color(C["wall_face"], C["wall_face_lo"], i / F)
                    pygame.draw.line(bg, col, (fr.left, fr.top + i), (fr.right - 1, fr.top + i))
                pygame.draw.line(bg, (100, 112, 160), (fr.left, fr.top), (fr.right - 1, fr.top), 1)
                pygame.draw.line(bg, (14, 16, 30), (fr.left, fr.bottom - 2), (fr.right - 1, fr.bottom - 2), 2)
                if rng.random() < 0.55 and 0 < x < self.m.w - 1:     # a painting!
                    pw, ph = rng.choice([(30, 13), (22, 13), (38, 12)])
                    pr = pygame.Rect(0, 0, pw, ph)
                    pr.center = (fr.centerx + rng.randint(-8, 8), fr.centery - 1)
                    pygame.draw.rect(bg, (198, 152, 64), pr.inflate(4, 4))
                    canvas = rng.choice(palette)
                    pygame.draw.rect(bg, canvas, pr)
                    for _ in range(3):
                        a = (rng.randint(pr.left, pr.right - 1), rng.randint(pr.top, pr.bottom - 1))
                        b = (rng.randint(pr.left, pr.right - 1), rng.randint(pr.top, pr.bottom - 1))
                        pygame.draw.line(bg, lerp_color(canvas, (255, 240, 210), rng.uniform(0.2, 0.6)), a, b, 1)
                    # a tiny museum spotlight on the painting
                    glowr = pygame.Surface((pw + 20, 10), pygame.SRCALPHA)
                    pygame.draw.ellipse(glowr, (255, 230, 170, 30), glowr.get_rect())
                    bg.blit(glowr, (pr.left - 10, pr.top - 6))
        return bg

    @staticmethod
    def _grad_strip(surf, x, y, w, h, direction, max_a):
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        n = h if direction in ("down", "up") else w
        for i in range(n):
            a = int(max_a * (1 - i / n) ** 2)
            if direction == "down":
                pygame.draw.line(s, (0, 0, 0, a), (0, i), (w, i))
            elif direction == "right":
                pygame.draw.line(s, (0, 0, 0, a), (i, 0), (i, h))
            else:
                pygame.draw.line(s, (0, 0, 0, a), (w - 1 - i, 0), (w - 1 - i, h))
        surf.blit(s, (x, y))

    def _bake_shadow(self):
        s = pygame.Surface((60, 26), pygame.SRCALPHA)
        for i in range(10):
            a = int(14 + i * 9)
            r = pygame.Rect(0, 0, 60 - i * 4, 26 - i * 2)
            r.center = (30, 13)
            pygame.draw.ellipse(s, (0, 0, 0, min(255, a)), r)
        s.set_alpha(150)
        return s

    def _bake_hatch(self):
        size = 56
        closed = pygame.Surface((size + 8, size + 8), pygame.SRCALPHA)
        o = 4
        r = pygame.Rect(o, o, size, size)
        # hazard stripes
        stripes = pygame.Surface((size, size), pygame.SRCALPHA)
        stripes.fill((24, 24, 26))
        for k in range(-size, size * 2, 12):
            pygame.draw.polygon(stripes, (232, 180, 40), [(k, 0), (k + 6, 0), (k + 6 - size, size), (k - size, size)])
        mask = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, size, size), border_radius=6)
        pygame.draw.rect(mask, (0, 0, 0, 0), (7, 7, size - 14, size - 14))
        stripes.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        closed.blit(stripes, r.topleft)
        plate = r.inflate(-14, -14)
        open_ = closed.copy()
        pygame.draw.rect(closed, (84, 90, 112), plate, border_radius=3)
        pygame.draw.rect(closed, (120, 128, 156), plate, 1, border_radius=3)
        for dx, dy in ((5, 5), (-6, 5), (5, -6), (-6, -6)):
            cx = plate.left + dx if dx > 0 else plate.right + dx
            cy = plate.top + dy if dy > 0 else plate.bottom + dy
            aa_circle(closed, (150, 158, 186), (cx, cy), 2)
        pygame.draw.line(closed, (40, 44, 60), (plate.left + 10, plate.centery + 6), (plate.right - 10, plate.centery + 6), 3)
        label = fx.text("title", 13, "EXIT", (232, 180, 40))
        closed.blit(label, (plate.centerx - label.get_width() // 2, plate.centery - 13))
        # open: a dark hole with a green glow coming up
        hole = pygame.Surface(plate.size, pygame.SRCALPHA)
        hole.fill((4, 10, 10))
        g = fx.radial_light(plate.w // 2, C["door_open"], peak=0.9, power=1.2, add=1.0)
        g = pygame.transform.smoothscale(g, plate.size)
        hole.blit(g, (0, 0), special_flags=pygame.BLEND_ADD)
        open_.blit(hole, plate.topleft)
        for i in range(4):                                           # ladder rungs
            y = plate.top + 6 + i * 9
            pygame.draw.line(open_, (40, 90, 70), (plate.left + 10, y), (plate.right - 10, y), 2)
        return closed, open_

    def _bake_pedestal(self):
        s = pygame.Surface((64, 64), pygame.SRCALPHA)
        pygame.draw.ellipse(s, (0, 0, 0, 90), (6, 40, 52, 18))
        pygame.draw.rect(s, (150, 156, 176), (10, 16, 44, 36), border_radius=6)
        pygame.draw.rect(s, (196, 200, 216), (10, 12, 44, 30), border_radius=6)
        pygame.draw.rect(s, (226, 228, 238), (14, 15, 36, 22), border_radius=4)
        pygame.draw.rect(s, (120, 126, 150), (10, 12, 44, 30), 1, border_radius=6)
        return s

    def _bake_footprint(self):
        s = pygame.Surface((22, 22), pygame.SRCALPHA)
        pygame.draw.ellipse(s, (*C["thief"], 255), (3, 2, 6, 9))
        pygame.draw.ellipse(s, (*C["thief"], 255), (13, 10, 6, 9))
        return s

    def _bake_lit_marker(self):
        s = pygame.Surface((T, T), pygame.SRCALPHA)
        s.fill((*C["cone"], 22))
        col = (*C["cone"], 170)
        L, i = 13, 5
        for (cx, cy, sx, sy) in ((i, i, 1, 1), (T - i - 1, i, -1, 1), (i, T - i - 1, 1, -1), (T - i - 1, T - i - 1, -1, -1)):
            pygame.draw.line(s, col, (cx, cy), (cx + sx * L, cy), 2)
            pygame.draw.line(s, col, (cx, cy), (cx, cy + sy * L), 2)
        return s

    def _bake_moonlight(self):
        """Light through the skylight: four soft panes on the floor."""
        size = int(2.4 * T)
        s = pygame.Surface((size // 3, size // 3), pygame.SRCALPHA)
        k = size // 3
        pane, gap = k * 0.22, k * 0.05
        ox, oy = k * 0.25, k * 0.25
        for i in range(2):
            for j in range(2):
                x = ox + i * (pane + gap)
                y = oy + j * (pane + gap)
                sk = k * 0.10
                pygame.draw.polygon(s, (255, 255, 255, 255),
                                    [(x + sk, y), (x + pane + sk, y), (x + pane, y + pane), (x, y + pane)])
        s = pygame.transform.smoothscale(s, (size // 6, size // 6))
        s = pygame.transform.smoothscale(s, (size, size))
        grad = fx.radial_light(size // 2, C["moon"], peak=0.85, power=0.8, add=0.55)
        s.blit(grad, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        return s

    def _bake_sidebar(self):
        s = pygame.Surface((cfg.SIDEBAR, self.H))
        for y in range(self.H):
            s.fill(lerp_color((14, 19, 38), (8, 11, 24), y / self.H), (0, y, cfg.SIDEBAR, 1))
        pygame.draw.line(s, C["panel_line"], (0, 0), (0, self.H), 2)
        glowline = pygame.Surface((14, self.H), pygame.SRCALPHA)
        for i in range(14):
            pygame.draw.line(glowline, (79, 195, 247, int(22 * (1 - i / 14))), (i, 0), (i, self.H))
        s.blit(glowline, (2, 0))
        return s

    # ======================================================================
    # Brain data for overlays
    # ======================================================================
    def set_brain(self, Q=None, visits=None, curve=None, mark=None):
        self.Q, self.visits = Q, visits
        self.curve, self.curve_mark = curve or [], mark

    # ======================================================================
    # Episode / step lifecycle
    # ======================================================================
    def new_episode(self, spawns, labels, tints=None, alphas=None, guard=((1, 3), cfg.E)):
        tints = tints or [None] * len(spawns)
        alphas = alphas or [255] * len(spawns)
        self.thieves = [ThiefView(sp, tint=tints[i], label=labels[i], alpha=alphas[i], main=(i == len(spawns) - 1))
                        for i, sp in enumerate(spawns)]
        self.guard = GuardView(*guard)
        self.guard.cone0 = self.guard.cone1 = self.m.cone(*guard[0], guard[1])
        self.footprints = []                      # [x, y, angle, age_steps, tint]
        self.gold_present = True
        self.gem_fly = 0.0
        self.gem_from = center(self.m.gold)
        self.hatch_u = 0.0
        self.hatch_target = 0.0
        self.ep_age = 0
        self.alert_age = -1
        self.caught_shake = 0
        self.timeout_age = -1
        self.danger = False
        self._deferred = None
        self.fx.clear()
        self._cone_cache_key = None

    def start_step(self, prevs, news, infos, guard_new):
        """prevs/news: env snapshots per thief (None if that thief is finished)."""
        for th, p, n, info in zip(self.thieves, prevs, news, infos):
            if p is None:
                continue
            th.p0, th.p1 = center(p["thief"]), center(n["thief"])
            th.a0 = th.a1
            if n["thief"] != p["thief"] or info.get("bumped"):
                th.a1 = DIR_ANGLE[n["thief_dir"]]
            th.bump = cfg.DIR_VEC[n["thief_dir"]] if info.get("bumped") else None
            th.waiting = n["thief"] == p["thief"] and not info.get("bumped")
            th.gold_now = info.get("gold", False)
            th.pending_outcome = info.get("outcome")
            th.outcome_step = n["steps"]
            if n["thief"] != p["thief"]:
                self.footprints.append([*th.p0, th.a1, 0, th.tint])
        for f in self.footprints:
            f[3] += 1
        self.footprints = [f for f in self.footprints if f[3] < 22]
        if guard_new is not None:
            g = self.guard
            g.p0, g.a0 = g.p1, g.a1
            g.p1 = center(guard_new["guard"])
            g.a1 = DIR_ANGLE[guard_new["guard_dir"]]
            g.d1 = guard_new["guard_dir"]
            g.cone0, g.cone1 = g.cone1, guard_new["cone"]
        main_new = news[-1]
        if main_new is not None:
            t = main_new["thief"]
            cone = self.guard.cone1
            self.danger = any((t[0] + dx, t[1] + dy) in cone for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)))

    def end_step(self):
        """The tween finished: fire arrival events (gold, caught, escape, timeout)."""
        g = self.guard
        g.p0, g.a0, g.cone0 = g.p1, g.a1, g.cone1
        for th in self.thieves:
            th.p0, th.a0 = th.p1, th.a1
            x, y = th.p1
            if th.gold_now:
                th.gold_now = False
                th.has_gold = True
                if th.main:
                    self.gold_present = False
                    self.gem_fly = 1.0
                    self.hatch_target = 1.0
                    self.fx.burst(x, y - 6, 26, C["gold"], speed=5, life=36, size=3.2)
                    self.fx.float_text("+GOLD", x, y - 44, C["gold"], size=30)
                    hx, hy = center(self.m.exit)
                    self.fx.float_text("HATCH UNLOCKED", hx - 30, hy - 46, C["door_open"], size=15, kind="ui_bold")
            outcome = getattr(th, "pending_outcome", None)
            if outcome and th.outcome is None:
                th.outcome = outcome
                th.end_age = 0
                self._fire_outcome(th, outcome)
        deferred = getattr(self, "_deferred", None)
        if deferred and all(o.outcome for o in self.thieves):
            self._deferred = None
            main, outcome = deferred
            word, col = {"caught": ("BUSTED", C["bad"]), "escape": ("CLEAN GETAWAY", C["door_open"]),
                         "timeout": ("TOO SLOW", (190, 196, 214))}[outcome]
            self.fx.stamp = fx.Stamp(word, f"FINAL BRAIN: {outcome.upper()} ON STEP {main.outcome_step}", col, angle=-5)

    def _fire_outcome(self, th, outcome):
        x, y = th.p1
        racing = len(self.thieves) > 1
        if th.main and racing and any(o.outcome is None for o in self.thieves):
            # ghost race still on: small toast now, the big stamp when everyone is done
            label = {"caught": ("BUSTED", C["bad"]), "escape": ("ESCAPED!", C["door_open"]),
                     "timeout": ("TOO SLOW", C["meh"])}[outcome]
            self.fx.float_text(label[0], x, y - 50, label[1], size=30)
            if outcome == "escape":
                self.fx.burst(x, y, 30, C["door_open"], speed=6, life=36, size=3, up_bias=2)
            elif outcome == "caught":
                self.fx.burst(x, y, 24, C["bad"], speed=5, life=30, size=3)
            self._deferred = (th, outcome)
            return
        if outcome == "caught":
            if th.main:
                self.alert_age = 0
                self.caught_shake = 14
                self.fx.shake = 13
                self.fx.flash, self.fx.flash_color = 1.0, (255, 40, 60)
                self.fx.burst(x, y, 34, C["bad"], speed=6, life=34, size=3.4)
                self.fx.stamp = fx.Stamp("BUSTED", f"SPOTTED ON STEP {th.outcome_step}", C["bad"], angle=-7)
            else:
                self.fx.burst(x, y, 14, C["bad"], speed=3, life=26, size=2.5)
        elif outcome == "escape":
            if th.main:
                self.fx.flash, self.fx.flash_color = 1.0, (120, 255, 190)
                self.fx.confetti(x, y, 90, [C["door_open"], C["gold"], C["thief"], (255, 255, 255), (255, 120, 170)])
                self.fx.burst(x, y, 40, C["door_open"], speed=7, life=40, size=3.4, up_bias=2)
                self.fx.float_text("+10", x, y - 60, C["door_open"], size=40)
                self.fx.stamp = fx.Stamp("CLEAN GETAWAY", f"ESCAPED IN {th.outcome_step} STEPS", C["door_open"], angle=-5)
            else:
                self.fx.burst(x, y, 16, C["door_open"], speed=3, life=26, size=2.5)
        elif outcome == "timeout" and th.main:
            self.timeout_age = 0
            self.fx.stamp = fx.Stamp("TOO SLOW", "THE SUN CAME UP", (190, 196, 214), angle=-4)

    def tick(self):
        """Advance frame-based animations (independent of the step tween)."""
        self.frame += 1
        self.ep_age += 1
        self.fx.update()
        self.gem_fly = max(0.0, self.gem_fly - 1 / 14)
        self.hatch_u += (self.hatch_target - self.hatch_u) * 0.10
        if self.alert_age >= 0:
            self.alert_age += 1
        if self.timeout_age >= 0:
            self.timeout_age += 1
        self.caught_shake = max(0, self.caught_shake - 1)
        for th in self.thieves:
            if th.outcome:
                th.end_age += 1

    # ======================================================================
    # Flashlight raycast
    # ======================================================================
    def _is_wall_px(self, x, y):
        return (int(x // T), int(y // T)) in self.m.walls or x < 0 or y < 0 or x >= self.bw or y >= self.bh

    def _cast(self, ox, oy, ang):
        dx, dy = math.cos(ang), math.sin(ang)
        step = 6.0
        d = 0.0
        while d < CONE_RANGE:
            nd = d + step
            if self._is_wall_px(ox + dx * nd, oy + dy * nd):
                lo, hi = d, nd                           # refine the hit point
                for _ in range(4):
                    mid = (lo + hi) / 2
                    if self._is_wall_px(ox + dx * mid, oy + dy * mid):
                        hi = mid
                    else:
                        lo = mid
                return lo + 2
            d = nd
        return CONE_RANGE

    def _cone_polygon(self, ox, oy, ang):
        key = (round(ox, 1), round(oy, 1), round(ang, 3))
        if key != self._cone_cache_key:
            n = 70
            pts = [(ox, oy)]
            for i in range(n):
                a = ang - CONE_HALF + 2 * CONE_HALF * i / (n - 1)
                d = self._cast(ox, oy, a)
                pts.append((ox + math.cos(a) * d, oy + math.sin(a) * d))
            self._cone_cache_key, self._cone_poly = key, pts
        return self._cone_poly

    def _cone_light(self, ox, oy, ang, intensity):
        R = int(CONE_RANGE)
        full = pygame.Surface((2 * R, 2 * R), pygame.SRCALPHA)
        poly = [(x - ox + R, y - oy + R) for x, y in self._cone_polygon(ox, oy, ang)]
        aa_poly(full, (255, 255, 255, 255), poly)
        # soft penumbra: shrink then grow (a cheap blur)
        mask = pygame.transform.smoothscale(full, (R // 2, R // 2))
        mask = pygame.transform.smoothscale(mask, (R, R))
        mask = pygame.transform.smoothscale(mask, (2 * R, 2 * R))
        mask.blit(self.L_cone, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        k = int(255 * intensity)
        mask.fill((k, k, k, k), special_flags=pygame.BLEND_RGBA_MULT)
        return mask

    # ======================================================================
    # Drawing
    # ======================================================================
    def _tween(self, t):
        return smoothstep(t)

    def draw(self, t, hud, fade=0.0, intro=None):
        """t = progress through the current step's tween, 0..1."""
        if intro is not None:
            self._draw_intro(intro)
            return
        b = self.board
        e = self._tween(t)
        b.blit(self.bg, (0, 0))

        # ---- props ----------------------------------------------------------
        self._draw_hatch(b)
        self._draw_rope(b)
        ped = self.pedestal
        gx_, gy_ = center(self.m.gold)
        b.blit(ped, (gx_ - 32, gy_ - 30))
        bob = math.sin(self.frame * 0.06) * 2.5
        for fxp, fyp, fa, age, tint in self.footprints:
            spr = pygame.transform.rotate(self.footprint, -math.degrees(fa) - 90)
            spr.set_alpha(int(150 * (1 - age / 22)))
            b.blit(spr, (fxp - spr.get_width() / 2, fyp - spr.get_height() / 2))

        # ---- characters -----------------------------------------------------
        g = self.guard
        gpx = lerp(g.p0[0], g.p1[0], e)
        gpy = lerp(g.p0[1], g.p1[1], e)
        gang = lerp_angle(g.a0, g.a1, ease_out_cubic(t * 1.4))
        gbob = math.sin(self.frame * 0.1 + 1.6) * 1.5
        thief_draws = []
        for th in self.thieves:
            x = lerp(th.p0[0], th.p1[0], e)
            y = lerp(th.p0[1], th.p1[1], e)
            if th.bump is not None:
                k = math.sin(math.pi * min(1, t)) * 9
                x += th.bump[0] * k
                y += th.bump[1] * k
            ang = lerp_angle(th.a0, th.a1, ease_out_cubic(t * 1.6))
            y += math.sin(self.frame * 0.1) * 2
            scale, alpha = 1.0, th.alpha
            if self.ep_age < 26:                                         # dropping in on the rope
                k = ease_out_back(self.ep_age / 26, 1.4)
                scale = lerp(1.9, 1.0, k)
                alpha = int(th.alpha * min(1, self.ep_age / 10))
            if th.outcome == "escape":
                k = min(1, th.end_age / 22)
                scale *= 1 - ease_out_cubic(k)
                ang += k * 6
            if th.outcome == "caught" and not th.main:
                alpha = int(alpha * max(0.0, 1 - th.end_age / 40))
            if th.main and self.caught_shake > 0:
                x += math.sin(self.caught_shake * 2.1) * 4
            thief_draws.append((th, x, y, ang, scale, alpha))
            if scale > 0.05 and alpha > 5:
                b.blit(self.shadow, (x - 30 + 4, y - 13 + 20))
        b.blit(self.shadow, (gpx - 30 + 4, gpy - 13 + 22))

        # ---- lighting ---------------------------------------------------------
        flicker = 0.93 + 0.045 * math.sin(self.frame * 0.13) + 0.025 * math.sin(self.frame * 0.71 + 1.3)
        lights = []
        mx, my = center(self.m.spawn)
        lights.append((self.L_moon, mx + 10, my + 12, 1.0))
        if self.gold_present:
            lights.append((self.L_gold, gx_, gy_ - 6, 0.85 + 0.15 * math.sin(self.frame * 0.06)))
        hx, hy = center(self.m.exit)
        lamp = (hx + 24, hy - 24)
        lights.append((self.L_red, *lamp, (1 - self.hatch_u) * (0.75 + 0.25 * math.sin(self.frame * 0.15))))
        lights.append((self.L_green, hx, hy, self.hatch_u))
        for th, x, y, ang, scale, alpha in thief_draws:
            if scale > 0.05 and alpha > 5:
                lights.append((self.L_thief if th.main else self.L_ghost, x, y, alpha / 255 * min(1, scale)))
        lights.append((self.L_guard, gpx, gpy, 1.0))
        if self.fx.flash > 0.05:
            main = thief_draws[-1]
            lights.append((self.L_flash, main[1], main[2], self.fx.flash * 0.8))
        cone_mask = self._cone_light(gpx, gpy, gang, flicker)
        R = int(CONE_RANGE)

        self.dark.fill((3, 5, 16, AMBIENT))
        scaled = []
        for surf, cx, cy, k in lights:
            if k <= 0.01:
                continue
            if k < 0.99:
                surf = surf.copy()
                v = int(255 * max(0, min(1, k)))
                surf.fill((v, v, v, v), special_flags=pygame.BLEND_RGBA_MULT)
            pos = (cx - surf.get_width() / 2, cy - surf.get_height() / 2)
            scaled.append((surf, pos))
            self.dark.blit(surf, pos, special_flags=pygame.BLEND_RGBA_SUB)
        self.dark.blit(cone_mask, (gpx - R, gpy - R), special_flags=pygame.BLEND_RGBA_SUB)
        b.blit(self.dark, (0, 0))
        for surf, pos in scaled:
            b.blit(surf, pos, special_flags=pygame.BLEND_ADD)
        b.blit(cone_mask, (gpx - R, gpy - R), special_flags=pygame.BLEND_ADD)

        # ---- overlays -------------------------------------------------------
        if "V" in self.overlays and self.visits is not None:
            self._draw_visits(b)
        if "H" in self.overlays and self.Q is not None and self.thieves[-1].outcome is None:
            self._draw_values(b)
        if "P" in self.overlays and self.Q is not None and self.thieves[-1].outcome is None:
            self._draw_policy(b)
        if "L" in self.overlays:
            for tile in g.cone1 | g.cone0:
                a = (e if tile in g.cone1 else 0) + ((1 - e) if tile in g.cone0 else 0)
                a = min(1.0, a)
                if a > 0.02:
                    self.lit_marker.set_alpha(int(255 * a))
                    b.blit(self.lit_marker, (tile[0] * T, tile[1] * T))


        # ---- gem + characters go on top of the lighting so they always read clearly ----
        if self.gold_present:
            draw_gem(b, gx_, gy_ - 6 + bob, 1.15)
        for th, x, y, ang, scale, alpha in thief_draws:
            if scale <= 0.05 or alpha <= 5:
                continue
            spr = thief_sprite(ang, th.has_gold, th.tint, self.frame)
            if scale != 1.0:
                spr = pygame.transform.rotozoom(spr, 0, scale)
            if alpha < 255:
                spr.set_alpha(alpha)
            b.blit(spr, (x - spr.get_width() / 2, y - spr.get_height() / 2))
        gspr = guard_sprite(gang, self.frame)
        b.blit(gspr, (gpx - SC, gpy - SC + gbob))
        if self.gem_fly > 0:                                         # gem flying into the bag
            main = thief_draws[-1]
            k = ease_out_cubic(1 - self.gem_fly)
            draw_gem(b, lerp(gx_, main[1], k), lerp(gy_ - 6, main[2], k), 1.15 * (1 - k * 0.8))

        # dust motes drifting in the beam
        if random.random() < 0.7:
            poly = self._cone_poly
            if poly:
                a = gang + random.uniform(-CONE_HALF, CONE_HALF) * 0.85
                d = random.uniform(0.25, 0.9) * CONE_RANGE
                px, py = gpx + math.cos(a) * d, gpy + math.sin(a) * d
                if not self._is_wall_px(px, py):
                    self.fx.mote(px, py, (255, 226, 160))
        self._draw_sparkles(b, gx_, gy_ - 6 + bob)
        self.fx.draw_additive(b)

        main_draw = thief_draws[-1]
        mth = main_draw[0]
        if self.danger and mth.outcome is None and self.ep_age > 26:
            pulse = (math.sin(self.frame * 0.22) + 1) / 2
            r = 30 + pulse * 5
            ring = pygame.Surface((90, 90), pygame.SRCALPHA)
            for w, a in ((7, 50), (3, 210)):
                pygame.draw.circle(ring, (*C["danger"], int(a * (0.55 + 0.45 * pulse))), (45, 45), int(r), w)
            b.blit(ring, (main_draw[1] - 45, main_draw[2] - 45))
        for th, x, y, ang, scale, alpha in thief_draws:
            if th.waiting and th.outcome is None and th.main and t < 1.5:
                self._draw_wait_bubble(b, x, y - 40)
            if th.label and th.outcome != "escape":
                self._draw_label(b, th.label, x, y - 44, th.tint or C["thief"], alpha)
        if self.alert_age >= 0:                                      # the guard's "!" alert badge
            k = ease_out_back(min(1, self.alert_age / 12), 2.6)
            if not hasattr(self, "_alert_spr"):
                a = pygame.Surface((96, 96), pygame.SRCALPHA)
                pygame.draw.circle(a, (255, 230, 120), (48, 48), 42)
                pygame.draw.circle(a, (230, 40, 60), (48, 48), 36)
                pygame.draw.polygon(a, (230, 40, 60), [(30, 80), (48, 94), (52, 78)])
                ex = fx.text("title", 56, "!", (255, 255, 255))
                a.blit(ex, (48 - ex.get_width() / 2, 46 - ex.get_height() / 2))
                self._alert_spr = pygame.transform.smoothscale(a, (40, 40))
            spr = pygame.transform.rotozoom(self._alert_spr, math.sin(self.alert_age * 0.3) * 8 * max(0, 1 - self.alert_age / 40), max(0.01, k))
            b.blit(spr, (gpx - spr.get_width() / 2 + 18, gpy - 46 - spr.get_height() / 2))

        self.fx.draw_normal(b)

        # ---- screen effects -------------------------------------------------
        b.blit(self.vignette, (0, 0))
        if self.alert_age >= 0:
            pulse = (math.sin(self.alert_age * 0.18) + 1) / 2
            self.red_vig.set_alpha(int(110 + 120 * pulse))
            b.blit(self.red_vig, (0, 0))
        if self.timeout_age >= 0:
            grey = pygame.Surface((self.bw, self.bh), pygame.SRCALPHA)
            grey.fill((40, 44, 60, int(min(150, self.timeout_age * 6))))
            b.blit(grey, (0, 0))
        if self.fx.flash > 0.02:
            fl = pygame.Surface((self.bw, self.bh), pygame.SRCALPHA)
            fl.fill((*self.fx.flash_color, int(55 * self.fx.flash)))
            b.blit(fl, (0, 0))
        self.fx.draw_texts(b)
        if self.fx.stamp:
            self.fx.stamp.draw(b, self.bw / 2, self.bh / 2 - 20)
        if fade > 0:
            blk = pygame.Surface((self.bw, self.bh))
            blk.fill((0, 0, 0))
            blk.set_alpha(int(255 * min(1, fade)))
            b.blit(blk, (0, 0))

        ox, oy = self.fx.shake_offset()
        self.screen.fill((0, 0, 0))
        self.screen.blit(b, (ox, oy))
        self._draw_sidebar(hud)

    # ---- small board pieces ----------------------------------------------
    def _draw_hatch(self, b):
        hx, hy = center(self.m.exit)
        u = self.hatch_u
        cl, op = self.hatch_closed, self.hatch_open
        pos = (hx - cl.get_width() / 2, hy - cl.get_height() / 2)
        if u < 0.98:
            b.blit(cl, pos)
        if u > 0.02:
            op = op.copy()
            op.set_alpha(int(255 * u))
            b.blit(op, pos)
            lid_h = int(20 * u)                                       # lid flipping up
            lid = pygame.Rect(0, 0, 44, max(2, lid_h))
            lid.midbottom = (hx, hy - 22)
            pygame.draw.rect(b, (70, 76, 98), lid, border_radius=3)
            pygame.draw.rect(b, (120, 128, 156), lid, 1, border_radius=3)
        lamp = (hx + 24, hy - 24)
        col = lerp_color(C["door_locked"], C["door_open"], u)
        aa_circle(b, (20, 22, 30), lamp, 6)
        aa_circle(b, col, lamp, 4)

    def _draw_rope(self, b):
        sx, sy = center(self.m.spawn)
        sway = math.sin(self.frame * 0.035) * 2.5
        top = (sx, sy - T / 2 - 6)
        bot = (sx + sway, sy - 6)
        pygame.draw.line(b, (90, 64, 40), top, bot, 4)
        pygame.draw.line(b, (160, 120, 80), (top[0] - 1, top[1]), (bot[0] - 1, bot[1]), 1)
        for i in range(1, 5):
            k = i / 5
            p = (lerp(top[0], bot[0], k), lerp(top[1], bot[1], k))
            pygame.draw.line(b, (60, 42, 26), (p[0] - 2, p[1] - 2), (p[0] + 2, p[1] + 1), 1)
        aa_circle(b, (120, 88, 56), bot, 4)

    def _draw_sparkles(self, b, cx, cy):
        if not self.gold_present:
            return
        for i, (ox, oy) in enumerate(((-16, -14), (15, -8), (6, 14), (-12, 10))):
            k = (math.sin(self.frame * 0.09 + i * 1.9) + 1) / 2
            k = k ** 3
            if k < 0.05:
                continue
            L = 3 + 8 * k
            col = (int(255 * k), int(230 * k), int(150 * k))
            x, y = cx + ox, cy + oy
            pygame.draw.line(b, col, (x - L, y), (x + L, y), 1)
            pygame.draw.line(b, col, (x, y - L), (x, y + L), 1)
            pygame.draw.circle(b, (255, 250, 220), (int(x), int(y)), 1)

    def _draw_wait_bubble(self, b, x, y):
        w, h = 34, 18
        bub = pygame.Surface((w + 4, h + 8), pygame.SRCALPHA)
        pygame.draw.rect(bub, (230, 233, 242, 230), (2, 2, w, h), border_radius=9)
        pygame.draw.polygon(bub, (230, 233, 242, 230), [(w // 2 - 3, h + 1), (w // 2 + 5, h + 1), (w // 2, h + 7)])
        for i in range(3):
            k = (math.sin(self.frame * 0.25 - i * 0.9) + 1) / 2
            pygame.draw.circle(bub, (40, 50, 80), (2 + 9 + i * 8, 2 + h // 2 - int(k * 2)), 2)
        b.blit(bub, (x - w / 2, y - h / 2))

    def _draw_label(self, b, label, x, y, color, alpha):
        s = fx.text("ui_bold", 12, label, (10, 12, 24))
        pill = pygame.Surface((s.get_width() + 14, s.get_height() + 4), pygame.SRCALPHA)
        pygame.draw.rect(pill, (*color, 235), pill.get_rect(), border_radius=9)
        pill.blit(s, (7, 2))
        pill.set_alpha(alpha)
        b.blit(pill, (x - pill.get_width() / 2, y - pill.get_height() / 2))

    # ---- brain overlays ---------------------------------------------------
    def _brain_state(self):
        g = self.guard
        gx, gy = int(g.p1[0] // T), int(g.p1[1] // T)
        gd = g.d1
        return gx, gy, gd, int(self.thieves[-1].has_gold)

    def _draw_values(self, b):
        gx, gy, gd, hg = self._brain_state()
        vals = {(x, y): float(self.Q[x, y, gx, gy, gd, hg].max()) for (x, y) in self.m.floor
                if self.Q[x, y, gx, gy, gd, hg].any()}            # skip never-explored states
        if not vals:
            return
        lo, hi = min(vals.values()), max(vals.values())
        span = (hi - lo) or 1
        cell = pygame.Surface((T - 6, T - 6), pygame.SRCALPHA)
        for (x, y), v in vals.items():
            col = cmap(PLASMA, (v - lo) / span)
            cell.fill((*col, 120))
            b.blit(cell, (x * T + 3, y * T + 3))
            label = f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"
            s = fx.text("ui_semi", 12, label, (255, 255, 255))
            b.blit(s, (x * T + T - s.get_width() - 6, y * T + T - s.get_height() - 4))

    def _draw_policy(self, b):
        gx, gy, gd, hg = self._brain_state()
        for (x, y) in self.m.floor:
            q = self.Q[x, y, gx, gy, gd, hg]
            if not q.any():
                continue
            a = int(q.argmax())
            cx, cy = center((x, y))
            if a == cfg.WAIT:
                pygame.draw.circle(b, (255, 255, 255), (int(cx), int(cy)), 7, 2)
                continue
            dx, dy = cfg.ACTION_VEC[a]
            tip = (cx + dx * 16, cy + dy * 16)
            base = (cx - dx * 10, cy - dy * 10)
            sx, sy = -dy * 8, dx * 8
            thick_line(b, (255, 255, 255, 200), base, (cx + dx * 4, cy + dy * 4), 4)
            aa_poly(b, (255, 255, 255, 230), [tip, (cx + dx * 3 + sx, cy + dy * 3 + sy), (cx + dx * 3 - sx, cy + dy * 3 - sy)])

    def _draw_visits(self, b):
        v = np.log1p(self.visits.astype(np.float64))
        hi = v.max() or 1
        cell = pygame.Surface((T, T), pygame.SRCALPHA)
        for (x, y) in self.m.floor:
            k = v[x, y] / hi
            cell.fill((*cmap(MAGMA, k), int(40 + 130 * k)))
            b.blit(cell, (x * T, y * T))

    # ======================================================================
    # Sidebar HUD
    # ======================================================================
    def _section(self, s, label, x, y):
        t = fx.text("ui_semi", 11, label, C["text_faint"], spacing=2)
        s.blit(t, (x, y))
        pygame.draw.line(s, C["panel_line"], (x + t.get_width() + 10, y + 7), (x + 324, y + 7), 1)

    def _draw_sidebar(self, hud):
        s = self.screen
        X0 = self.bw
        s.blit(self.side_bg, (X0, 0))
        x = X0 + 28
        y = 22
        t1 = fx.text("title", 46, "MIDNIGHT", C["text"])
        t2 = fx.text("title", 46, "HEIST", C["gold"])
        s.blit(t1, (x, y))
        g2 = fx.glow(t2, 6, 1)
        s.blit(g2, (x + t1.get_width() + 12 - 12, y - 12), special_flags=pygame.BLEND_ADD)
        s.blit(t2, (x + t1.get_width() + 12, y))
        s.blit(fx.text("ui_semi", 12, hud.get("subtitle", self.title_sub), C["text_dim"], spacing=2), (x, y + 64))
        # speed / pause / rec badge
        badge = hud.get("badge")
        if badge:
            bt = fx.text("ui_bold", 11, badge, C["text"], spacing=2)
            br = pygame.Rect(0, 0, bt.get_width() + 18, 22)
            br.topright = (self.bw - 12, 12)
            pill = pygame.Surface(br.size, pygame.SRCALPHA)
            col = (200, 40, 60) if "REC" in badge else (20, 26, 48)
            pygame.draw.rect(pill, (*col, 210), pill.get_rect(), border_radius=11)
            pygame.draw.rect(pill, (*C["panel_line"], 255), pill.get_rect(), 1, border_radius=11)
            pill.blit(bt, (9, 4))
            if "REC" in badge and (self.frame // 20) % 2 == 0:
                pygame.draw.circle(pill, (255, 255, 255), (br.w - 14, 11), 4)
            s.blit(pill, br.topleft)
        y += 100

        # ---- night card ----
        self._section(s, "TONIGHT", x, y)
        y += 22
        s.blit(fx.text("title", 34, f"NIGHT {hud.get('episode', 1)}", C["text"]), (x, y))
        st = fx.text("ui_med", 14, f"STEP {hud.get('step', 0)} / {cfg.MAX_STEPS}", C["text_dim"])
        s.blit(st, (x + 324 - st.get_width(), y + 18))
        y += 50
        pygame.draw.rect(s, (24, 30, 54), (x, y, 324, 5), border_radius=3)
        frac = min(1, hud.get("step", 0) / cfg.MAX_STEPS)
        if frac > 0:
            pygame.draw.rect(s, C["thief"], (x, y, int(324 * frac), 5), border_radius=3)
        y += 16
        status, col = hud.get("status", ("SNEAKING", C["thief"]))
        stt = fx.text("ui_bold", 13, status, col, spacing=2)
        pill = pygame.Rect(x, y, stt.get_width() + 34, 28)
        pygame.draw.rect(s, (*[int(c * 0.22) for c in col],), pill, border_radius=14)
        pygame.draw.rect(s, col, pill, 1, border_radius=14)
        pulse = (math.sin(self.frame * 0.15) + 1) / 2
        aa_circle(s, lerp_color(col, (255, 255, 255), pulse * 0.4), (x + 15, y + 14), 4)
        s.blit(stt, (x + 26, y + 6))
        ret = hud.get("ret", 0.0)
        rt = fx.text("ui_semi", 14, f"RETURN {ret:+.2f}", C["text_dim"])
        s.blit(rt, (x + 324 - rt.get_width(), y + 6))
        y += 46

        # ---- brain panel ----
        if hud.get("ghosts"):
            self._section(s, "GHOST RACE", x, y)
            y += 24
            for label, col, outcome in hud["ghosts"]:
                aa_circle(s, col, (x + 8, y + 11), 6)
                s.blit(fx.text("ui_semi", 15, label, C["text"]), (x + 24, y + 1))
                oc = {"caught": ("BUSTED", C["bad"]), "escape": ("ESCAPED", C["good"]),
                      "timeout": ("TOO SLOW", C["meh"])}.get(outcome, ("SNEAKING", C["text_faint"]))
                ot = fx.text("ui_bold", 12, oc[0], oc[1], spacing=1)
                s.blit(ot, (x + 324 - ot.get_width(), y + 4))
                y += 30
            y += 162 - 30 * len(hud["ghosts"])
        else:
            self._section(s, "WHAT THE THIEF IS THINKING", x, y)
            y += 24
            q = hud.get("q")
            act = hud.get("action")
            if hud.get("brainless"):
                msg = fx.text("ui_semi", 14, "NO BRAIN YET.  PICKING MOVES AT RANDOM.", C["text_dim"])
                s.blit(msg, (x, y + 4))
                s.blit(fx.text("ui", 13, "Run  python train.py  to give it one.", C["text_faint"]), (x, y + 26))
                y += 24
            names = cfg.THIEF_ACTION_NAMES
            if q is not None:
                qlo, qhi = float(np.min(q)), float(np.max(q))
                qspan = (qhi - qlo) or 1.0
            for i in range(5):
                ry = y + i * 30
                chosen = (i == act)
                if chosen:
                    hl = pygame.Surface((324, 26), pygame.SRCALPHA)
                    pygame.draw.rect(hl, (*C["thief"], 34), hl.get_rect(), border_radius=6)
                    s.blit(hl, (x, ry - 3))
                    pygame.draw.rect(s, C["thief"], (x, ry - 3, 3, 26), border_radius=2)
                icx, icy = x + 17, ry + 10
                ic = C["thief"] if chosen else C["text_dim"]
                if i < 4:
                    dx, dy = cfg.ACTION_VEC[i]
                    sx_, sy_ = -dy * 5, dx * 5
                    aa_poly(s, ic, [(icx + dx * 7, icy + dy * 7), (icx - dx * 3 + sx_, icy - dy * 3 + sy_),
                                    (icx - dx * 3 - sx_, icy - dy * 3 - sy_)])
                else:
                    pygame.draw.circle(s, ic, (icx, icy), 5, 2)
                s.blit(fx.text("ui_semi" if chosen else "ui", 13, names[i], C["text"] if chosen else C["text_dim"]), (x + 32, ry + 2))
                bx0, bw = x + 104, 150
                pygame.draw.rect(s, (24, 30, 54), (bx0, ry + 6, bw, 8), border_radius=4)
                if q is not None:
                    v = float(q[i])
                    k = (v - qlo) / qspan                         # 0 = worst option, 1 = best
                    L = max(6, int(k * bw))
                    if v < -5:
                        colb = C["bad"]                           # this move gets you caught
                    elif k > 0.999:
                        colb = C["thief"]
                    else:
                        colb = lerp_color((70, 84, 128), C["good"], k)
                    pygame.draw.rect(s, colb, (bx0, ry + 6, L, 8), border_radius=4)
                    vt = fx.text("ui_med", 13, f"{v:+.2f}", C["text"] if chosen else C["text_dim"])
                    s.blit(vt, (x + 320 - vt.get_width(), ry + 2))
            y += 5 * 30 + 12

        # ---- scoreboard ----
        self._section(s, "SCOREBOARD", x, y)
        y += 22
        sb = hud.get("score", {"escape": 0, "caught": 0, "timeout": 0, "history": []})
        for j, (key, lab, col) in enumerate((("escape", "ESCAPED", C["good"]), ("caught", "BUSTED", C["bad"]),
                                             ("timeout", "TOO SLOW", C["meh"]))):
            cx = x + j * 112
            s.blit(fx.text("title", 30, str(sb[key]), col), (cx, y))
            s.blit(fx.text("ui_semi", 10, lab, C["text_faint"], spacing=1), (cx, y + 42))
        y += 64
        hist = sb["history"][-26:]
        for j, o in enumerate(hist):
            col = {"escape": C["good"], "caught": C["bad"]}.get(o, C["meh"])
            aa_circle(s, col, (x + 6 + j * 12.4, y + 5), 4)
        y += 22

        # ---- learning curve ----
        self._section(s, "HOW IT LEARNED  (GREEDY WIN RATE)", x, y)
        y += 22
        box = pygame.Rect(x, y, 324, 58)
        pygame.draw.rect(s, (14, 19, 38), box, border_radius=6)
        if self.curve:
            eps = [c[0] for c in self.curve]
            emax = max(eps)
            pts = [(box.left + 6 + (e_ / emax) * (box.w - 12), box.bottom - 6 - w_ * (box.h - 12)) for e_, w_ in self.curve]
            if len(pts) > 1:
                fill = pts + [(pts[-1][0], box.bottom - 6), (pts[0][0], box.bottom - 6)]
                area = pygame.Surface(s.get_size(), pygame.SRCALPHA)
                pygame.draw.polygon(area, (*C["thief"], 40), fill)
                s.blit(area, (0, 0))
                pygame.draw.aalines(s, C["thief"], False, pts)
            if self.curve_mark is not None:
                mxp = box.left + 6 + min(1, self.curve_mark / emax) * (box.w - 12)
                pygame.draw.line(s, C["gold"], (mxp, box.top + 4), (mxp, box.bottom - 4), 1)
                lt = fx.text("ui_semi", 10, "THIS BRAIN", C["gold"])
                s.blit(lt, (min(mxp + 4, box.right - lt.get_width() - 4), box.top + 4))
            s.blit(fx.text("ui", 10, "0", C["text_faint"]), (box.left + 4, box.bottom + 2))
            et = fx.text("ui", 10, f"{emax:,} episodes", C["text_faint"])
            s.blit(et, (box.right - et.get_width() - 2, box.bottom + 2))
        else:
            s.blit(fx.text("ui", 12, "run train.py to see the curve", C["text_faint"]), (box.left + 10, box.top + 20))
        y += 80

        # ---- controls ----
        keys = [("SPACE", "pause"), ("1 2 3", "speed"), ("N", "next"), ("H", "values"), ("P", "policy"),
                ("V", "visits"), ("L", "light"), ("R", "record"), ("ESC", "quit")]
        cx, cy = x, max(y, self.H - 66)
        for k, lab in keys:
            kt = fx.text("ui_bold", 10, k, C["text"])
            lt = fx.text("ui", 11, lab, C["text_dim"] if k[0] not in self.overlays else C["thief"])
            w = kt.get_width() + 10 + 5 + lt.get_width() + 12
            if cx + w > x + 330:
                cx = x
                cy += 26
            kr = pygame.Rect(cx, cy, kt.get_width() + 10, 18)
            on = len(k) == 1 and k in self.overlays
            pygame.draw.rect(s, (40, 70, 100) if on else (24, 30, 54), kr, border_radius=4)
            pygame.draw.rect(s, C["thief"] if on else C["panel_line"], kr, 1, border_radius=4)
            s.blit(kt, (kr.x + 5, kr.y + 3))
            s.blit(lt, (kr.right + 5, kr.y + 2))
            cx += w

    # ======================================================================
    # Intro card
    # ======================================================================
    def _draw_intro(self, age):
        s = self.screen
        s.fill((3, 4, 10))
        k = ease_out_cubic(min(1, age / 50))
        spacing = int(lerp(40, 6, k))
        w1 = fx.text("title", 104, "MIDNIGHT", C["text"], spacing=spacing)
        w2 = fx.text("title", 104, "HEIST", C["gold"], spacing=spacing)
        gap = 34
        title = pygame.Surface((w1.get_width() + gap + w2.get_width(), w1.get_height()), pygame.SRCALPHA)
        title.blit(w1, (0, 0))
        title.blit(w2, (w1.get_width() + gap, 0))
        g2 = pygame.Surface(title.get_size(), pygame.SRCALPHA)
        g2.blit(w2, (w1.get_width() + gap, 0))
        gl = fx.glow(g2, 14, 1)
        cx, cy = self.W / 2, self.H / 2 - 40
        a = int(255 * k)
        v = int(120 * k)
        gl.fill((v, v, v, 255), special_flags=pygame.BLEND_RGBA_MULT)
        title.set_alpha(a)
        s.blit(gl, (cx - gl.get_width() / 2, cy - gl.get_height() / 2), special_flags=pygame.BLEND_ADD)
        s.blit(title, (cx - title.get_width() / 2, cy - title.get_height() / 2))
        if age > 30:
            k2 = ease_out_cubic(min(1, (age - 30) / 30))
            sub = fx.text("ui_semi", 16, "A REINFORCEMENT LEARNING HEIST", C["text_dim"], spacing=6).copy()
            sub.set_alpha(int(255 * k2))
            s.blit(sub, (cx - sub.get_width() / 2, cy + 70 + (1 - k2) * 10))
            sub2 = fx.text("ui", 14, self.title_sub, C["thief"], spacing=3).copy()
            sub2.set_alpha(int(255 * k2))
            s.blit(sub2, (cx - sub2.get_width() / 2, cy + 104 + (1 - k2) * 10))
        # a flashlight sweeping across the title
        if not hasattr(self, "_beam"):
            self._beam = pygame.Surface((620, self.H))
            self._beam.fill((0, 0, 0))
            for i in range(210):
                k_ = (1 - abs(i - 105) / 105) ** 2 * 0.16
                pygame.draw.line(self._beam, (int(255 * k_), int(224 * k_), int(140 * k_)),
                                 (i * 2, 0), (i * 2 + 160, self.H), 2)
        sweep = (age * 12) % (self.W + 700) - 420
        s.blit(self._beam, (sweep, 0), special_flags=pygame.BLEND_ADD)

    # ======================================================================
    def present(self):
        pygame.display.flip()

    def frame_rgb(self) -> bytes:
        tobytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        return tobytes(self.screen, "RGB")
