"""
render.py: draws Midnight Heist. Reads env snapshots, never changes the game.

Frame recipe, every frame:
  1. the baked museum (art.py): floors, walls, paintings, statues, columns
  2. floor props: footprints, exit hatch, gold pedestal
  3. NIGHT: fill the board with darkness, then carve out every light
     (static: moonbeams, picture lights, sconces | dynamic: the guard's torch,
     the vault searchlight, the gold, the thief, the hatch lamp)
  4. add coloured light back on top, then things that glow by themselves
  5. brain overlays (values / policy / visits / lit tiles)
  6. gem, characters (walk cycles), turret, neon sign, particles
  7. post: bloom, vignette, film grain, alarm, stamps, camera punch-in, letterbox
  8. the sidebar HUD
"""
from __future__ import annotations

import math
import os
import random

import numpy as np
import pygame
import pygame.gfxdraw as gfx

import config as cfg
import fx
from art import MuseumArt
from fx import ease_in_cubic, ease_out_back, ease_out_cubic, lerp, lerp_angle, lerp_color, smoothstep

C = cfg.C
T = 64                       # set for real when the Renderer is created
K = 1.0                      # T / 64
DIR_ANGLE = [math.atan2(dy, dx) for dx, dy in cfg.DIR_VEC]
AMBIENT = 172                # how dark the night is (0-255)

PLASMA = [(13, 8, 135), (126, 3, 168), (204, 71, 120), (248, 149, 64), (240, 249, 33)]
MAGMA = [(0, 0, 4), (81, 18, 124), (183, 55, 121), (252, 137, 97), (252, 253, 191)]


def cmap(stops, t):
    t = max(0.0, min(1.0, t)) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return lerp_color(stops[i], stops[i + 1], t - i)


def center(tile):
    return (tile[0] * T + T / 2, tile[1] * T + T / 2)


def aa_circle(surf, color, c, r, fill=True):
    x, y, r = int(round(c[0])), int(round(c[1])), max(1, int(round(r)))
    if fill:
        gfx.filled_circle(surf, x, y, r, color)
    gfx.aacircle(surf, x, y, r, color)


def aa_poly(surf, color, pts):
    pts = [(int(round(x)), int(round(y))) for x, y in pts]
    gfx.filled_polygon(surf, pts, color)
    gfx.aapolygon(surf, pts, color)


def thick_line(surf, color, a, b, w):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy) or 1
    nx, ny = -dy / L * w / 2, dx / L * w / 2
    aa_poly(surf, color, [(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)])


# ==========================================================================
# Character sprites: drawn at 3x then smooth-scaled (free antialiasing),
# cached per (facing, walk phase) so animation costs almost nothing.
# ==========================================================================
SS = 3
_sprite_cache: dict = {}


def _spr_size():
    return int(1.9 * T)


def _capsule(surf, color, a, b, r):
    pygame.draw.circle(surf, color, a, r)
    pygame.draw.circle(surf, color, b, r)
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy) or 1
    nx, ny = -dy / L * r, dx / L * r
    pygame.draw.polygon(surf, color, [(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny),
                                      (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)])


def _crescent(surf, color, c, f_ang, r_out, r_in, half_deg):
    n = 18
    pts = []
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
    c = _spr_size() * SS / 2
    u = K * SS

    def at(fw, sw):
        return (c + (f[0] * fw + sd[0] * sw) * u, c + (f[1] * fw + sd[1] * sw) * u)
    return at, (lambda v: v * u)


def _quant(ang, n=96):
    q = int(round(ang / math.tau * n)) % n
    return q, q / n * math.tau


def thief_sprite(ang, has_gold, tint=None, phase=0.0, moving=False):
    q, ang = _quant(ang)
    ph = int(phase * 8) % 8 if moving else -1
    key = ("thief", T, q, has_gold, tint, ph)
    if key in _sprite_cache:
        return _sprite_cache[key]
    rim = tint or C["thief"]
    n = _spr_size()
    big = pygame.Surface((n * SS, n * SS), pygame.SRCALPHA)
    at, R = _frame(ang)
    stride = math.sin(ph / 8 * math.tau) * 5.5 if moving else 0.0
    for side, sgn in ((-1, 1), (1, -1)):                          # feet
        pygame.draw.circle(big, (10, 12, 22), at(1 + sgn * stride, side * 5.5), R(4))
    if has_gold:                                                  # loot sack
        pygame.draw.circle(big, (110, 76, 22), at(-15, 0), R(11.5))
        pygame.draw.circle(big, (206, 160, 62), at(-15, 0), R(10))
        pygame.draw.circle(big, (240, 202, 110), at(-17, -3), R(5))
        pygame.draw.circle(big, (140, 100, 36), at(-6, 0), R(3.5))
        d = fx.text("ui_bold", max(8, int(11 * K * SS)), "$", (110, 74, 18))
        p = at(-15, 0)
        big.blit(d, (p[0] - d.get_width() / 2, p[1] - d.get_height() / 2))
    for side, sgn in ((-1, -1), (1, 1)):                          # arms swing opposite to feet
        hand = at(8 + sgn * stride * 0.7, side * 15)
        _capsule(big, rim, at(-1, side * 11), hand, R(6.5))
        _capsule(big, (52, 64, 104), at(-1, side * 11), hand, R(4.8))
        pygame.draw.circle(big, (30, 34, 54), hand, R(4.2))
    _capsule(big, rim, at(-2, -8), at(-2, 8), R(14))              # shoulders, glowing rim
    _capsule(big, (26, 31, 54), at(-2, -8), at(-2, 8), R(11.6))
    for off in (-8, -2):
        pygame.draw.line(big, (74, 86, 128), at(off, -16), at(off, 16), int(R(2.6)))
    pygame.draw.circle(big, (14, 17, 30), at(2, 0), R(9.6))        # beanie
    pygame.draw.circle(big, (40, 46, 74), at(-1, -3), R(3.2))
    _crescent(big, rim, at(2, 0), ang, R(9.7), R(5.6), 78)         # the mask
    for side in (-1, 1):
        pygame.draw.circle(big, (255, 255, 255), at(7.6, side * 3.7), R(2.2))
        pygame.draw.circle(big, (10, 12, 24), at(8.6, side * 3.7), R(1.1))
    spr = pygame.transform.smoothscale(big, (n, n))
    _sprite_cache[key] = spr
    return spr


def guard_sprite(ang, phase=0.0, moving=False):
    q, ang = _quant(ang)
    ph = int(phase * 8) % 8 if moving else -1
    key = ("guard", T, q, ph)
    if key in _sprite_cache:
        return _sprite_cache[key]
    n = _spr_size()
    big = pygame.Surface((n * SS, n * SS), pygame.SRCALPHA)
    at, R = _frame(ang)
    red = C["guard"]
    navy = (46, 54, 100)
    stride = math.sin(ph / 8 * math.tau) * 6 if moving else 0.0
    for side, sgn in ((-1, 1), (1, -1)):                          # boots
        pygame.draw.circle(big, (8, 8, 14), at(1 + sgn * stride, side * 6), R(4.6))
    hand = at(5 - stride * 0.6, -17)                              # free arm swings
    _capsule(big, red, at(-1, -12), hand, R(7))
    _capsule(big, navy, at(-1, -12), hand, R(5.2))
    _capsule(big, red, at(0, 12), at(13, 13), R(7))               # torch arm
    _capsule(big, navy, at(0, 12), at(13, 13), R(5.2))
    _capsule(big, (90, 96, 126), at(12, 13), at(25, 13), R(3.6))  # torch
    _capsule(big, (170, 176, 200), at(24, 13), at(28, 13), R(5))
    pygame.draw.circle(big, (255, 248, 210), at(29.5, 13), R(3.4))
    _capsule(big, red, at(-2, -10), at(-2, 10), R(15.2))          # shoulders, red trim
    _capsule(big, navy, at(-2, -10), at(-2, 10), R(12.8))
    for side in (-1, 1):
        _capsule(big, (222, 176, 76), at(-5, side * 16.5), at(1, side * 16.5), R(2.6))
    pygame.draw.circle(big, (255, 214, 90), at(5, -8), R(2.6))      # badge
    _crescent(big, (10, 12, 24), at(2, 0), ang, R(14.5), R(8.5), 72)  # cap brim
    pygame.draw.circle(big, (24, 28, 56), at(1, 0), R(10.4))
    pygame.draw.circle(big, red, at(1, 0), R(10.4), max(1, int(R(1.8))))
    pygame.draw.circle(big, (255, 214, 90), at(8, 0), R(2.3))
    pygame.draw.circle(big, (56, 64, 106), at(-2, -3), R(3.2))
    spr = pygame.transform.smoothscale(big, (n, n))
    _sprite_cache[key] = spr
    return spr


def turret_sprite(ang):
    q, ang = _quant(ang, 120)
    key = ("turret", T, q)
    if key in _sprite_cache:
        return _sprite_cache[key]
    n = _spr_size()
    big = pygame.Surface((n * SS, n * SS), pygame.SRCALPHA)
    at, R = _frame(ang)
    pygame.draw.circle(big, (20, 22, 30), at(0, 0), R(13))
    pygame.draw.circle(big, (70, 76, 96), at(0, 0), R(11))
    _capsule(big, (40, 44, 60), at(0, 0), at(14, 0), R(7.5))
    _capsule(big, (120, 126, 150), at(2, 0), at(14, 0), R(5.5))
    pygame.draw.circle(big, (255, 220, 225), at(16, 0), R(4.6))
    pygame.draw.circle(big, (90, 96, 120), at(-4, -4), R(3))
    spr = pygame.transform.smoothscale(big, (n, n))
    _sprite_cache[key] = spr
    return spr


def draw_gem(surf, cx, cy, scale=1.0, alpha=255):
    k = scale * K
    pts = [(-13, -4), (-7, -12), (7, -12), (13, -4), (0, 13)]
    P = [(cx + x * k, cy + y * k) for x, y in pts]
    aa_poly(surf, (*C["gold_dark"], alpha), P)
    aa_poly(surf, (*C["gold"], alpha), [P[0], P[1], P[2], P[3], (cx, cy + 10 * k)])
    aa_poly(surf, (255, 236, 160, alpha), [P[1], (cx, cy - 12 * k), (cx - 3 * k, cy - 4 * k), P[0]])
    aa_poly(surf, (*C["gold_dark"], alpha), [P[3], P[4], (cx + 3 * k, cy - 4 * k)])
    pygame.draw.aaline(surf, (255, 246, 200), P[0], P[3])


def draw_jewel(surf, cx, cy, color, scale=1.0, alpha=255):
    """A cut gemstone (the bonus jewels, not the main prize): an octagon with a table."""
    k = scale * K
    R_, r_ = 10 * k, 5.5 * k
    outer = [(cx + math.cos(a) * R_, cy + math.sin(a) * R_ * 0.92) for a in [i * math.pi / 4 + math.pi / 8 for i in range(8)]]
    inner = [(cx + math.cos(a) * r_, cy - 1.5 * k + math.sin(a) * r_ * 0.9) for a in [i * math.pi / 4 + math.pi / 8 for i in range(8)]]
    dark = tuple(int(c * 0.45) for c in color)
    light = tuple(min(255, int(c * 0.6 + 110)) for c in color)
    aa_poly(surf, (*dark, alpha), outer)
    for i in range(8):                               # facets: alternate light and dark
        col = color if i % 2 else light if i < 4 else dark
        aa_poly(surf, (*col, alpha), [outer[i], outer[(i + 1) % 8], inner[(i + 1) % 8], inner[i]])
    aa_poly(surf, (*light, alpha), inner)
    aa_circle(surf, (255, 255, 255, alpha), (cx - 2.5 * k, cy - 4 * k), max(1.2, 1.8 * k))


JEWEL_COLORS = [(80, 200, 255), (255, 80, 170), (120, 255, 150), (200, 130, 255)]


# ==========================================================================
# Views: what the renderer remembers between frames
# ==========================================================================
WHY_NAMES = {"bias": "baseline", "fatal": "walks into a light", "lit_soon": "light coming here next",
             "doomed": "dead end: no way out", "near_light": "close to a light", "progress": "gets closer",
             "distance": "how far to go", "progress_gold": "closer, with the loot", "grab_gold": "grabs the gold",
             "escape": "escapes!", "jewel_progress": "closer to a jewel", "grab_jewel": "grabs a jewel",
             "guard_close": "a guard is near", "wait": "waits"}


class ThiefView:
    def __init__(self, tile, tint=None, label=None, alpha=255, main=True):
        self.p0 = self.p1 = center(tile)
        self.a0 = self.a1 = DIR_ANGLE[cfg.S]
        self.tint, self.label, self.alpha, self.main = tint, label, alpha, main
        self.has_gold = False
        self.bump = None
        self.waiting = False
        self.outcome = None
        self.pending_outcome = None
        self.caught_by = None
        self.end_age = 0
        self.outcome_step = 0
        self.gold_now = False
        self.gem_now = None


class GuardView:
    def __init__(self, tile, d):
        self.p0 = self.p1 = center(tile)
        self.a0 = self.a1 = DIR_ANGLE[d]
        self.d1 = d
        self.cone0 = self.cone1 = frozenset()


class SearchView:
    def __init__(self, tile, d):
        self.p = center(tile) if tile else None
        self.a0 = self.a1 = DIR_ANGLE[d] if d is not None else 0.0
        self.d1 = d if d is not None else 0
        self.cone0 = self.cone1 = frozenset()


# ==========================================================================
# The renderer
# ==========================================================================
class Renderer:
    def __init__(self, museum, title_sub="PHASE 1  ·  Q-LEARNING THIEF", tile=None, offscreen=False):
        global T, K
        pygame.init()
        self.m = museum
        T = tile or self._pick_tile(museum)
        K = T / 64
        self.bw, self.bh = museum.w * T, museum.h * T
        self.W, self.H = self.bw + cfg.SIDEBAR, self.bh
        if offscreen:                  # the web build draws into one fixed canvas itself
            self.screen = pygame.Surface((self.W, self.H)).convert()
        else:
            self.screen = pygame.display.set_mode((self.W, self.H))
            pygame.display.set_caption("Midnight Heist")
        self.board = pygame.Surface((self.bw, self.bh)).convert()
        self.dark = pygame.Surface((self.bw, self.bh), pygame.SRCALPHA)
        self.title_sub = title_sub
        self.frame = 0
        self.fx = fx.FX()
        self.overlays = {"L"}
        self.qfunc = None
        self.visits = None
        self.curve = []
        self.curve_mark = None
        self.cone_range = 3.65 * T
        self.cone_half = math.radians(35)

        self.art = MuseumArt(museum, T)
        self.side_bg = self._bake_sidebar()
        self.vignette = fx.vignette(self.bw, self.bh, 200)
        self.red_vig = fx.vignette(self.bw, self.bh, 235, (200, 20, 40))
        self.shadow = self._bake_shadow()
        self.hatch_closed, self.hatch_open = self._bake_hatch()
        self.pedestal = self._bake_pedestal()
        self.footprint = self._bake_footprint()
        self.lit_marker = self._bake_lit_marker(C["cone"])
        self.search_marker = self._bake_lit_marker(C["search"])
        self.preview_marker = self._bake_preview_marker()
        self.dark_static = pygame.Surface((self.bw, self.bh), pygame.SRCALPHA)
        self.dark_static.fill((3, 5, 14, AMBIENT))
        self.dark_static.blit(self.art.static_light, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)

        r = int(self.cone_range)
        self.L_cone = fx.radial_light(r, (255, 214, 140), peak=0.92, power=0.9, add=0.36)
        self.L_core = fx.radial_light(r, (255, 230, 180), peak=0.30, power=1.4, add=0.18)
        self.L_scone = fx.radial_light(r, (255, 90, 110), peak=0.85, power=0.85, add=0.70)
        self.L_thief = fx.radial_light(int(1.3 * T), C["thief"], peak=0.55, power=1.5, add=0.32)
        self.L_ghost = fx.radial_light(int(1.0 * T), C["thief"], peak=0.28, power=1.6, add=0.25)
        self.L_guard = fx.radial_light(int(0.9 * T), (255, 200, 150), peak=0.40, power=1.6, add=0.25)
        self.L_gold = fx.radial_light(int(1.6 * T), C["gold"], peak=0.75, power=1.5, add=0.36)
        self.L_red = fx.radial_light(int(0.95 * T), C["door_locked"], peak=0.6, power=1.5, add=0.7)
        self.L_green = fx.radial_light(int(1.7 * T), C["door_open"], peak=0.95, power=1.3, add=0.75)
        self.L_neon_r = fx.radial_light(int(1.4 * T), (255, 60, 80), peak=0.6, power=1.4, add=0.6)
        self.L_neon_g = fx.radial_light(int(1.4 * T), (60, 255, 160), peak=0.6, power=1.4, add=0.6)
        self.L_led = fx.radial_light(int(0.6 * T), (255, 40, 60), peak=0.6, power=1.5, add=0.9)
        self.L_flash = fx.radial_light(int(2.8 * T), (255, 255, 255), peak=1.0, power=1.2, add=0.9)
        self._ray_cache = {}
        self.race_sub = "BEST BRAIN: {o} ON STEP {s}"
        self.L_jewel = fx.radial_light(int(1.0 * T), (170, 220, 255), peak=0.6, power=1.5, add=0.4)
        self.laser_glow = {g: self._bake_laser(tiles) for g, tiles in getattr(museum, "laser_tiles", {}).items()}

        self.zoom = 1.0
        self.zoom_target = 1.0
        self.focus = (self.bw / 2, self.bh / 2)
        self.letterbox = 0.0
        self.letter_target = 0.0
        self.new_episode([self.m.spawn], [None])

    # ---- window size: fit your screen ---------------------------------------
    @staticmethod
    def _pick_tile(museum):
        if cfg.TILE != "auto":
            return int(cfg.TILE)
        cap = cfg.TILE_MAX if museum.h > 10 else 88          # small maps get bigger tiles
        if os.environ.get("SDL_VIDEODRIVER") == "dummy":
            return cap
        info = pygame.display.Info()
        dw, dh = info.current_w or 1600, info.current_h or 900
        t = min(cap, int(dh * 0.88 / museum.h), int((dw * 0.96 - cfg.SIDEBAR) / museum.w))
        return max(36, t)

    # ======================================================================
    # Baking (done once)
    # ======================================================================
    def _bake_laser(self, tiles):
        """One laser group: (light surface for the darkness layer, its top-left,
        the two beam end points). The light is a blurred line: soft red spill."""
        xs = sorted(tiles)
        horiz = len({y for _, y in xs}) == 1
        a, b = xs[0], xs[-1]
        if horiz:
            p0, p1 = ((a[0]) * T, (a[1] + 0.5) * T), ((b[0] + 1) * T, (b[1] + 0.5) * T)
        else:
            p0, p1 = ((a[0] + 0.5) * T, (a[1]) * T), ((b[0] + 0.5) * T, (b[1] + 1) * T)
        pad = int(0.9 * T)
        x0, y0 = int(min(p0[0], p1[0])) - pad, int(min(p0[1], p1[1])) - pad
        w, h = int(abs(p1[0] - p0[0])) + 2 * pad, int(abs(p1[1] - p0[1])) + 2 * pad
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        ax, ay, bx, by = p0[0] - x0, p0[1] - y0, p1[0] - x0, p1[1] - y0
        L2 = (bx - ax) ** 2 + (by - ay) ** 2
        u = np.clip(((xs - ax) * (bx - ax) + (ys - ay) * (by - ay)) / L2, 0, 1)
        d = np.hypot(xs - (ax + u * (bx - ax)), ys - (ay + u * (by - ay)))
        inten = 0.5 * np.exp(-(d / (0.42 * T)) ** 2) + 0.5 * np.exp(-(d / (0.09 * T)) ** 2)
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        rgb = pygame.surfarray.pixels3d(mask)
        for i, c in enumerate((255, 40, 70)):
            rgb[..., i] = (c * inten * 0.85).T.astype(np.uint8)
        del rgb
        al = pygame.surfarray.pixels_alpha(mask)
        al[:] = (235 * inten).T.astype(np.uint8)
        del al
        return mask, (x0, y0), p0, p1

    def _bake_shadow(self):
        w, h = int(46 * K), int(20 * K)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        for i in range(10):
            r = pygame.Rect(0, 0, w - i * w // 12, h - i * h // 12)
            r.center = (w // 2, h // 2)
            pygame.draw.ellipse(s, (0, 0, 0, min(255, 14 + i * 9)), r)
        s.set_alpha(160)
        return s

    def _bake_hatch(self):
        size = int(50 * K)
        pad = int(4 * K)
        closed = pygame.Surface((size + pad * 2, size + pad * 2), pygame.SRCALPHA)
        r = pygame.Rect(pad, pad, size, size)
        stripes = pygame.Surface((size, size), pygame.SRCALPHA)
        stripes.fill((24, 24, 26))
        st = max(6, int(10 * K))
        for kx in range(-size, size * 2, st):
            pygame.draw.polygon(stripes, (232, 180, 40), [(kx, 0), (kx + st // 2, 0), (kx + st // 2 - size, size), (kx - size, size)])
        mask = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, size, size), border_radius=int(6 * K))
        b = int(6 * K)
        pygame.draw.rect(mask, (0, 0, 0, 0), (b, b, size - 2 * b, size - 2 * b))
        stripes.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        closed.blit(stripes, r.topleft)
        plate = r.inflate(-2 * b, -2 * b)
        open_ = closed.copy()
        pygame.draw.rect(closed, (84, 90, 112), plate, border_radius=3)
        pygame.draw.rect(closed, (124, 132, 160), plate, 1, border_radius=3)
        for cx, cy in ((plate.left + 4, plate.top + 4), (plate.right - 5, plate.top + 4),
                       (plate.left + 4, plate.bottom - 5), (plate.right - 5, plate.bottom - 5)):
            aa_circle(closed, (150, 158, 186), (cx, cy), max(1, 2 * K))
        pygame.draw.line(closed, (40, 44, 60), (plate.left + 8, plate.centery + 5), (plate.right - 8, plate.centery + 5), max(2, int(3 * K)))
        hole = pygame.Surface(plate.size, pygame.SRCALPHA)
        hole.fill((4, 10, 10))
        g = pygame.transform.smoothscale(fx.radial_light(max(4, plate.w // 2), C["door_open"], peak=0.9, power=1.2, add=1.0), plate.size)
        hole.blit(g, (0, 0), special_flags=pygame.BLEND_ADD)
        open_.blit(hole, plate.topleft)
        for i in range(4):
            y = plate.top + int(5 * K) + i * int(8 * K)
            pygame.draw.line(open_, (40, 100, 76), (plate.left + 8, y), (plate.right - 8, y), max(1, int(2 * K)))
        return closed, open_

    def _bake_pedestal(self):
        k = K
        s = pygame.Surface((int(60 * k), int(60 * k)), pygame.SRCALPHA)
        pygame.draw.ellipse(s, (0, 0, 0, 110), (5 * k, 38 * k, 50 * k, 18 * k))
        pygame.draw.rect(s, (110, 116, 136), (9 * k, 16 * k, 42 * k, 34 * k), border_radius=int(6 * k))
        pygame.draw.rect(s, (186, 190, 206), (9 * k, 12 * k, 42 * k, 26 * k), border_radius=int(6 * k))
        pygame.draw.rect(s, (220, 222, 234), (13 * k, 15 * k, 34 * k, 18 * k), border_radius=int(4 * k))
        return s

    def _bake_footprint(self):
        s = pygame.Surface((int(20 * K), int(20 * K)), pygame.SRCALPHA)
        pygame.draw.ellipse(s, (*C["thief"], 255), (3 * K, 2 * K, 5 * K, 8 * K))
        pygame.draw.ellipse(s, (*C["thief"], 255), (12 * K, 9 * K, 5 * K, 8 * K))
        return s

    def _bake_lit_marker(self, color):
        s = pygame.Surface((T, T), pygame.SRCALPHA)
        s.fill((*color, 20))
        col = (*color, 170)
        L, i = int(12 * K), int(5 * K)
        for (cx, cy, sx, sy) in ((i, i, 1, 1), (T - i - 1, i, -1, 1), (i, T - i - 1, 1, -1), (T - i - 1, T - i - 1, -1, -1)):
            pygame.draw.line(s, col, (cx, cy), (cx + sx * L, cy), 2)
            pygame.draw.line(s, col, (cx, cy), (cx, cy + sy * L), 2)
        return s

    def _bake_preview_marker(self):
        """Easy mode (C): diagonal red hatching on tiles that will be lit NEXT turn."""
        s = pygame.Surface((T, T), pygame.SRCALPHA)
        s.fill((255, 60, 80, 26))
        step = max(6, int(10 * K))
        for o in range(-T, T, step):
            pygame.draw.line(s, (255, 90, 110, 120), (o, T), (o + T, 0), max(1, int(2 * K)))
        pygame.draw.rect(s, (255, 90, 110, 150), s.get_rect(), max(1, int(1.5 * K)))
        return s

    def _bake_grain(self):
        out = []
        rng = np.random.default_rng(3)
        hw, hh = self.bw // 2, self.bh // 2
        for _ in range(4):
            g = (rng.random((hw, hh)) ** 6 * 9).astype(np.uint8)
            s = pygame.Surface((hw, hh))
            pygame.surfarray.blit_array(s, np.stack([g] * 3, -1))
            out.append(pygame.transform.scale(s, (self.bw, self.bh)))
        return out

    def _bake_sidebar(self):
        s = pygame.Surface((cfg.SIDEBAR, self.H))
        for y in range(self.H):
            s.fill(lerp_color((14, 19, 38), (7, 10, 22), y / self.H), (0, y, cfg.SIDEBAR, 1))
        pygame.draw.line(s, C["panel_line"], (0, 0), (0, self.H), 2)
        gl = pygame.Surface((14, self.H), pygame.SRCALPHA)
        for i in range(14):
            pygame.draw.line(gl, (79, 205, 255, int(22 * (1 - i / 14))), (i, 0), (i, self.H))
        s.blit(gl, (2, 0))
        return s

    # ======================================================================
    # Brain data for overlays
    # ======================================================================
    def set_brain(self, qfunc=None, visits=None, curve=None, mark=None, curve_title=None):
        self.qfunc, self.visits = qfunc, visits
        self._qmap_key = None
        self.curve, self.curve_mark = curve or [], mark
        self.curve_title = curve_title or "HOW IT LEARNED  (GREEDY WIN RATE)"

    # ======================================================================
    # Episode / step lifecycle
    # ======================================================================
    def new_episode(self, spawns, labels, tints=None, alphas=None, snap=None):
        tints = tints or [None] * len(spawns)
        alphas = alphas or [255] * len(spawns)
        self.thieves = [ThiefView(sp, tint=tints[i], label=labels[i], alpha=alphas[i], main=(i == len(spawns) - 1))
                        for i, sp in enumerate(spawns)]
        if snap is None:
            snap = {"guards": [((4, 4), cfg.E, frozenset())],
                    "lights": [(p, cfg.N, frozenset()) for p in getattr(self.m, "turrets", [])],
                    "lasers": {}, "gems": list(getattr(self.m, "gems", []))}
        self.guards = []
        for pos, d, cone in snap["guards"]:
            g = GuardView(pos, d)
            g.cone0 = g.cone1 = cone
            self.guards.append(g)
        self.searches = []
        for pos, d, cone in snap.get("lights", []):
            sv = SearchView(pos, d)
            sv.cone0 = sv.cone1 = cone
            self.searches.append(sv)
        self.guard = self.guards[0]
        self.search = self.searches[0] if self.searches else SearchView(None, None)
        self.lasers0 = dict(snap.get("lasers", {}))
        self.lasers1 = dict(self.lasers0)
        self.jewels = list(snap.get("gems", []))
        self.jewel_fly = []                      # [x0, y0, color, age]
        self.alert_xy = None
        self.footprints = []
        self.gold_present = True
        self.gem_fly = 0.0
        self.hatch_u = 0.0
        self.hatch_target = 0.0
        self.ep_age = 0
        self.alert_age = -1
        self.alert_pos = None
        self.caught_shake = 0
        self.timeout_age = -1
        self.danger = False
        self._deferred = None
        self.zoom_target = 1.0
        self.letter_target = 0.0
        self.fx.clear()

    def start_step(self, prevs, news, infos, guard_new):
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
            th.caught_by = info.get("caught_by")
            th.outcome_step = n["steps"]
            if n["thief"] != p["thief"]:
                self.footprints.append([*th.p0, th.a1, 0])
        for f in self.footprints:
            f[3] += 1
        self.footprints = [f for f in self.footprints if f[3] < 26]
        if guard_new is not None:
            for g, (pos, d, cone) in zip(self.guards, guard_new["guards"]):
                g.p0, g.a0 = g.p1, g.a1
                g.p1 = center(pos)
                g.a1 = DIR_ANGLE[d]
                g.d1 = d
                g.cone0, g.cone1 = g.cone1, cone
            for sv, (pos, d, cone) in zip(self.searches, guard_new.get("lights", [])):
                sv.a0 = sv.a1
                sv.a1 = DIR_ANGLE[d]
                sv.d1 = d
                sv.cone0, sv.cone1 = sv.cone1, cone
            self.lasers0, self.lasers1 = self.lasers1, dict(guard_new.get("lasers", {}))
        for th, info in zip(self.thieves, infos):
            if th.main and info.get("gem") is not None:
                th.gem_now = info["gem"]
        main_new = news[-1]
        if main_new is not None:
            t = main_new["thief"]
            lit = self.lit_now()
            self.danger = any((t[0] + dx, t[1] + dy) in lit for dx, dy in cfg.DIR_VEC)

    def lit_now(self):
        lit = set()
        for v in self.guards + self.searches:
            lit |= v.cone1
        for g_, on in self.lasers1.items():
            if on:
                lit |= set(self.m.laser_tiles[g_])
        return lit

    def end_step(self):
        for g in self.guards:
            g.p0, g.a0, g.cone0 = g.p1, g.a1, g.cone1
        for sv in self.searches:
            sv.a0, sv.cone0 = sv.a1, sv.cone1
        self.lasers0 = dict(self.lasers1)
        for th in self.thieves:
            th.p0, th.a0 = th.p1, th.a1
            x, y = th.p1
            gi = getattr(th, "gem_now", None)
            if gi is not None:
                th.gem_now = None
                pos = self.m.gems[gi]
                if pos in self.jewels:
                    self.jewels.remove(pos)
                col = JEWEL_COLORS[gi % len(JEWEL_COLORS)]
                self.jewel_fly.append([x, y, col, 0])
                self.fx.burst(x, y - 6, 24, col, speed=4.5 * K, life=34, size=2.8 * K)
                self.fx.float_text(f"+{cfg.R_GEM:g} JEWEL", x, y - 44 * K, col, size=int(24 * K))
            if th.gold_now:
                th.gold_now = False
                th.has_gold = True
                if th.main:
                    self.gold_present = False
                    self.gem_fly = 1.0
                    self.hatch_target = 1.0
                    self.fx.burst(x, y - 6, 30, C["gold"], speed=5 * K, life=40, size=3.2 * K)
                    self.fx.float_text("+GOLD", x, y - 44 * K, C["gold"], size=int(30 * K))
                    hx, hy = center(self.m.exit)
                    self.fx.float_text("HATCH UNLOCKED", hx - 40 * K, hy + 46 * K, C["door_open"], size=int(15 * K), kind="ui_bold")
            if th.pending_outcome and th.outcome is None:
                th.outcome = th.pending_outcome
                th.end_age = 0
                self._fire_outcome(th, th.outcome)
        if self._deferred and all(o.outcome for o in self.thieves):
            main, outcome = self._deferred
            self._deferred = None
            word, col = {"caught": ("BUSTED", C["bad"]), "escape": ("CLEAN GETAWAY", C["door_open"]),
                         "timeout": ("TOO SLOW", (190, 196, 214))}[outcome]
            self.fx.stamp = fx.Stamp(word, self.race_sub.format(o=outcome.upper(), s=main.outcome_step), col, angle=-5)
            self.letter_target = 1.0

    def _fire_outcome(self, th, outcome):
        x, y = th.p1
        racing = len(self.thieves) > 1
        if th.main and racing and any(o.outcome is None for o in self.thieves):
            label = {"caught": ("BUSTED", C["bad"]), "escape": ("ESCAPED!", C["door_open"]),
                     "timeout": ("TOO SLOW", C["meh"])}[outcome]
            self.fx.float_text(label[0], x, y - 50 * K, label[1], size=int(30 * K))
            self.fx.burst(x, y, 28, label[1], speed=6 * K, life=36, size=3 * K, up_bias=1.5)
            self._deferred = (th, outcome)
            return
        if outcome == "caught":
            if th.main:
                self.alert_age = 0
                self.alert_pos = th.caught_by
                self.alert_xy = self._culprit(th)
                self.caught_shake = 16
                self.fx.shake = 12 * K
                self.fx.flash, self.fx.flash_color = 1.0, (255, 40, 60)
                self.fx.burst(x, y, 40, C["bad"], speed=6 * K, life=36, size=3.4 * K)
                if th.caught_by == "laser":
                    self.fx.stamp = fx.Stamp("BUSTED", f"TRIPPED THE LASER ON STEP {th.outcome_step}", C["bad"], angle=-7)
                else:
                    who = "THE SEARCHLIGHT" if th.caught_by == "searchlight" else "THE GUARD"
                    self.fx.stamp = fx.Stamp("BUSTED", f"SPOTTED BY {who} ON STEP {th.outcome_step}", C["bad"], angle=-7)
                self.zoom_target, self.focus, self.letter_target = 1.14, (x, y), 1.0
            else:
                self.fx.burst(x, y, 14, C["bad"], speed=3 * K, life=26, size=2.5 * K)
        elif outcome == "escape":
            if th.main:
                self.fx.flash, self.fx.flash_color = 1.0, (120, 255, 190)
                self.fx.confetti(x, y, 110, [C["door_open"], C["gold"], C["thief"], (255, 255, 255), (255, 120, 170)])
                self.fx.burst(x, y, 44, C["door_open"], speed=7 * K, life=44, size=3.4 * K, up_bias=2)
                self.fx.float_text("+10", x, y - 60 * K, C["door_open"], size=int(40 * K))
                self.fx.stamp = fx.Stamp("CLEAN GETAWAY", f"ESCAPED IN {th.outcome_step} STEPS", C["door_open"], angle=-5)
                self.zoom_target, self.focus, self.letter_target = 1.10, (x, y), 1.0
            else:
                self.fx.burst(x, y, 16, C["door_open"], speed=3 * K, life=26, size=2.5 * K)
        elif outcome == "timeout" and th.main:
            self.timeout_age = 0
            self.fx.stamp = fx.Stamp("TOO SLOW", "THE SUN CAME UP", (190, 196, 214), angle=-4)
            self.letter_target = 1.0

    def _culprit(self, th):
        """Pixel position of whoever caught the thief: the nearest guard or
        turret whose light covers the thief's tile (or the thief, for a laser)."""
        tile = (int(th.p1[0] // T), int(th.p1[1] // T))
        if th.caught_by == "laser":
            return th.p1
        pool = self.searches if th.caught_by == "searchlight" else self.guards
        hits = [v for v in pool if tile in v.cone1 or tile in v.cone0 or (v.p if hasattr(v, "p") else v.p1) == th.p1]
        pool = hits or pool
        if not pool:
            return th.p1
        def where(v):
            return v.p if isinstance(v, SearchView) else v.p1
        return min((where(v) for v in pool), key=lambda p: (p[0] - th.p1[0]) ** 2 + (p[1] - th.p1[1]) ** 2)

    def tick(self):
        self.frame += 1
        for j in self.jewel_fly:
            j[3] += 1
        self.jewel_fly = [j for j in self.jewel_fly if j[3] < 40]
        self.ep_age += 1
        self.fx.update()
        self.gem_fly = max(0.0, self.gem_fly - 1 / 16)
        self.hatch_u += (self.hatch_target - self.hatch_u) * 0.08
        if self.alert_age >= 0:
            self.alert_age += 1
        if self.timeout_age >= 0:
            self.timeout_age += 1
        self.caught_shake = max(0, self.caught_shake - 1)
        self.zoom += (self.zoom_target - self.zoom) * 0.06
        self.letterbox += (self.letter_target - self.letterbox) * 0.08
        for th in self.thieves:
            if th.outcome:
                th.end_age += 1

    # ======================================================================
    # Raycast lights
    # ======================================================================
    def _is_wall_px(self, x, y):
        if x < 0 or y < 0 or x >= self.bw or y >= self.bh:
            return True
        return (int(x // T), int(y // T)) in self.m.walls

    def _cast(self, ox, oy, ang, rng):
        """Distance from (ox, oy) to the first wall along `ang` (grid DDA: hop
        from tile edge to tile edge instead of creeping pixel by pixel)."""
        dx, dy = math.cos(ang), math.sin(ang)
        tx, ty = int(ox // T), int(oy // T)
        step_x = 1 if dx > 0 else -1
        step_y = 1 if dy > 0 else -1
        inv_x = abs(T / dx) if abs(dx) > 1e-9 else 1e18
        inv_y = abs(T / dy) if abs(dy) > 1e-9 else 1e18
        next_x = ((tx + (step_x > 0)) * T - ox) / dx if abs(dx) > 1e-9 else 1e18
        next_y = ((ty + (step_y > 0)) * T - oy) / dy if abs(dy) > 1e-9 else 1e18
        walls, W, H = self.m.walls, self.m.w, self.m.h
        while True:
            if next_x < next_y:
                d = next_x
                tx += step_x
                next_x += inv_x
            else:
                d = next_y
                ty += step_y
                next_y += inv_y
            if d >= rng:
                return rng
            if not (0 <= tx < W and 0 <= ty < H) or (tx, ty) in walls:
                return d + 2 * K

    def _rays(self, ox, oy, ang, half, rng, n, skip_self=False):
        key = (round(ox, 1), round(oy, 1), round(ang, 3), round(half, 3), n)
        hit = self._ray_cache.get(key)
        if hit is not None:
            return hit
        if len(self._ray_cache) > 400:
            self._ray_cache.clear()
        pts = [(ox, oy)]
        start = T * 0.45 if skip_self else 0.0
        for i in range(n):
            a = ang - half + 2 * half * i / (n - 1)
            if skip_self:      # a turret sits on a blocking tile: start the ray outside it
                sx, sy = ox + math.cos(a) * start, oy + math.sin(a) * start
                d = start + self._cast(sx, sy, a, rng - start)
            else:
                d = self._cast(ox, oy, a, rng)
            pts.append((ox + math.cos(a) * d, oy + math.sin(a) * d))
        self._ray_cache[key] = pts
        return pts

    def _beam(self, ox, oy, ang, tex, core_tex, intensity, skip_self=False):
        """A soft raycast beam with a brighter core, premultiplied, size 2R x 2R.
        The polygon is drawn small and smooth-scaled up: that IS the soft penumbra."""
        R = int(self.cone_range)
        q = max(8, R // 2)
        f = q / (2 * R)
        small = pygame.Surface((q, q), pygame.SRCALPHA)
        poly = [((x - ox + R) * f, (y - oy + R) * f) for x, y in self._rays(ox, oy, ang, self.cone_half, self.cone_range, 56, skip_self)]
        aa_poly(small, (255, 255, 255, 255), poly)
        if core_tex is not None:
            cpoly = [((x - ox + R) * f, (y - oy + R) * f) for x, y in self._rays(ox, oy, ang, self.cone_half * 0.38, self.cone_range, 20, skip_self)]
            core = pygame.Surface((q, q), pygame.SRCALPHA)
            aa_poly(core, (255, 255, 255, 255), cpoly)
        mask = pygame.transform.smoothscale(small, (2 * R, 2 * R))
        mask.blit(tex, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        if core_tex is not None:
            core = pygame.transform.smoothscale(core, (2 * R, 2 * R))
            core.blit(core_tex, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            mask.blit(core, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
        v = int(255 * max(0, min(1, intensity)))
        if v < 255:
            mask.fill((v, v, v, v), special_flags=pygame.BLEND_RGBA_MULT)
        return mask

    # ======================================================================
    # Drawing
    # ======================================================================
    def draw(self, t, hud, fade=0.0, intro=None):
        if intro is not None:
            self._draw_intro(intro)
            return
        b = self.board
        e = smoothstep(t)
        b.blit(self.art.bg, (0, 0))

        # ---- floor props ----------------------------------------------------
        self._draw_hatch(b)
        gx_, gy_ = center(self.m.gold)
        b.blit(self.pedestal, (gx_ - self.pedestal.get_width() / 2, gy_ - 30 * K))
        for fxp, fyp, fa, age in self.footprints:
            spr = pygame.transform.rotate(self.footprint, -math.degrees(fa) - 90)
            spr.set_alpha(int(140 * (1 - age / 26)))
            b.blit(spr, (fxp - spr.get_width() / 2, fyp - spr.get_height() / 2))

        # ---- where is everyone this frame? -----------------------------------
        gposes = []                                   # (x, y, angle, moving) per guard
        for g in self.guards:
            gposes.append((lerp(g.p0[0], g.p1[0], e), lerp(g.p0[1], g.p1[1], e),
                           lerp_angle(g.a0, g.a1, ease_out_cubic(min(1, t * 1.3))), g.p0 != g.p1 and t < 1))
        gpx, gpy, gang, g_moving = gposes[0]
        sangs = [lerp_angle(sv.a0, sv.a1, smoothstep(min(1, t * 1.1))) for sv in self.searches]
        sv = self.search
        thief_draws = []
        for th in self.thieves:
            x, y = lerp(th.p0[0], th.p1[0], e), lerp(th.p0[1], th.p1[1], e)
            if th.bump is not None:
                kk = math.sin(math.pi * min(1, t)) * 9 * K
                x += th.bump[0] * kk
                y += th.bump[1] * kk
            ang = lerp_angle(th.a0, th.a1, ease_out_cubic(min(1, t * 1.6)))
            moving = th.p0 != th.p1 and t < 1
            scale, alpha = 1.0, th.alpha
            if self.ep_age < 30:                                    # dropping in on the rope
                kk = ease_out_back(self.ep_age / 30, 1.4)
                scale = lerp(2.0, 1.0, kk)
                alpha = int(th.alpha * min(1, self.ep_age / 10))
            if th.outcome == "escape":
                kk = min(1, th.end_age / 26)
                scale *= 1 - ease_in_cubic(kk)
                ang += kk * 7
            if th.outcome == "caught" and not th.main:
                alpha = int(alpha * max(0.0, 1 - th.end_age / 40))
            if th.main and self.caught_shake > 0:
                x += math.sin(self.caught_shake * 2.1) * 4 * K
            thief_draws.append((th, x, y, ang, scale, alpha, moving, t))
            if scale > 0.05 and alpha > 5:
                b.blit(self.shadow, (x - self.shadow.get_width() / 2 + 3 * K, y - self.shadow.get_height() / 2 + 16 * K))
        for x_, y_, _, _ in gposes:
            b.blit(self.shadow, (x_ - self.shadow.get_width() / 2 + 3 * K, y_ - self.shadow.get_height() / 2 + 17 * K))
        # lasers: 0..1 how "on" each group is this frame (they snap on with a flicker)
        laser_lv = {}
        for g_ in self.laser_glow:
            on0, on1 = self.lasers0.get(g_, False), self.lasers1.get(g_, False)
            if on0 == on1:
                lv = 1.0 if on1 else 0.0
            elif on1:
                lv = 0.0 if t < 0.35 else (1.0 if (self.frame // 2) % 2 or t > 0.7 else 0.3)
            else:
                lv = max(0.0, 1 - t * 2.5)
            laser_lv[g_] = lv

        # ---- lighting ---------------------------------------------------------
        flicker = 0.93 + 0.045 * math.sin(self.frame * 0.13) + 0.025 * math.sin(self.frame * 0.71 + 1.3)
        lights = []
        if self.gold_present:
            lights.append((self.L_gold, gx_, gy_ - 6 * K, 0.85 + 0.15 * math.sin(self.frame * 0.06)))
        hx, hy = center(self.m.exit)
        lamp = (hx + 22 * K, hy - 22 * K)
        lights.append((self.L_red, *lamp, (1 - self.hatch_u) * (0.75 + 0.25 * math.sin(self.frame * 0.15))))
        lights.append((self.L_green, hx, hy, self.hatch_u))
        neon = getattr(self.art, "neon_rect", None)
        neon_on = self._neon_level()
        if neon:
            lights.append((self.L_neon_r, neon.centerx, neon.bottom + 20 * K, (1 - self.hatch_u) * neon_on))
            lights.append((self.L_neon_g, neon.centerx, neon.bottom + 20 * K, self.hatch_u * neon_on))
        for th, x, y, ang, scale, alpha, mv, _ in thief_draws:
            if scale > 0.05 and alpha > 5:
                lights.append((self.L_thief if th.main else self.L_ghost, x, y, alpha / 255 * min(1, scale)))
        for x_, y_, _, _ in gposes:
            lights.append((self.L_guard, x_, y_, 1.0))
        led_on = (self.frame // 18) % 2 == 0
        for s_ in self.searches:
            lights.append((self.L_led, s_.p[0], s_.p[1], 0.9 if led_on else 0.35))
        for g_, (surf, (lx, ly), _, _) in self.laser_glow.items():
            if laser_lv[g_] > 0.01:
                lights.append((surf, lx + surf.get_width() / 2, ly + surf.get_height() / 2,
                               laser_lv[g_] * (0.85 + 0.15 * math.sin(self.frame * 0.5))))
        for jx, jy in self.jewels:
            cx_, cy_ = center((jx, jy))
            lights.append((self.L_jewel, cx_, cy_, 0.7 + 0.3 * math.sin(self.frame * 0.08 + jx)))
        if self.fx.flash > 0.05:
            m_ = thief_draws[-1]
            lights.append((self.L_flash, m_[1], m_[2], self.fx.flash * 0.8))
        R = int(self.cone_range)
        beams = [(self._beam(x_, y_, a_, self.L_cone, self.L_core, flicker), x_, y_) for x_, y_, a_, _ in gposes]
        sweep = 0.92 + 0.08 * math.sin(self.frame * 0.4)
        for s_, a_ in zip(self.searches, sangs):
            beams.append((self._beam(s_.p[0], s_.p[1], a_, self.L_scone, None, sweep, skip_self=True), *s_.p))

        self.dark = self.dark_static.copy()
        scaled = []
        for surf, cx, cy, kk in lights:
            if kk <= 0.01:
                continue
            if kk < 0.99:
                surf = surf.copy()
                v = int(255 * max(0, min(1, kk)))
                surf.fill((v, v, v, v), special_flags=pygame.BLEND_RGBA_MULT)
            pos = (cx - surf.get_width() / 2, cy - surf.get_height() / 2)
            scaled.append((surf, pos))
            self.dark.blit(surf, pos, special_flags=pygame.BLEND_RGBA_SUB)
        for surf, cx, cy in beams:
            self.dark.blit(surf, (cx - R, cy - R), special_flags=pygame.BLEND_RGBA_SUB)
        b.blit(self.dark, (0, 0))
        b.blit(self.art.static_light, (0, 0), special_flags=pygame.BLEND_ADD)
        for surf, pos in scaled:
            b.blit(surf, pos, special_flags=pygame.BLEND_ADD)
        for surf, cx, cy in beams:
            b.blit(surf, (cx - R, cy - R), special_flags=pygame.BLEND_ADD)
        for piece, pos in self.art.glow_pieces:
            b.blit(piece, pos)

        # ---- overlays -------------------------------------------------------
        if "V" in self.overlays and self.visits is not None:
            self._draw_visits(b)
        state = hud.get("state")
        if self.qfunc is not None and state is not None and self.thieves[-1].outcome is None:
            if "H" in self.overlays:
                self._draw_values(b, state)
            if "P" in self.overlays:
                self._draw_policy(b, state)
        if "L" in self.overlays:
            for cone0, cone1, mk in ([(g.cone0, g.cone1, self.lit_marker) for g in self.guards] +
                                     [(s_.cone0, s_.cone1, self.search_marker) for s_ in self.searches]):
                for tile in cone1 | cone0:
                    a = min(1.0, (e if tile in cone1 else 0) + ((1 - e) if tile in cone0 else 0))
                    if a > 0.02:
                        mk.set_alpha(int(255 * a))
                        b.blit(mk, (tile[0] * T, tile[1] * T))

        if "C" in self.overlays and hud.get("preview"):
            self.preview_marker.set_alpha(int(150 + 90 * math.sin(self.frame * 0.12)))
            for tile in hud["preview"]:
                b.blit(self.preview_marker, (tile[0] * T, tile[1] * T))

        # ---- gem, rope, characters, turret, neon ------------------------------
        bob = math.sin(self.frame * 0.06) * 2.5 * K
        if self.gold_present:
            self._draw_god_rays(b, gx_, gy_ - 6 * K + bob)
            draw_gem(b, gx_, gy_ - 6 * K + bob, 1.15)
        self._draw_rope(b)
        for jx, jy in self.jewels:
            cx_, cy_ = center((jx, jy))
            col = JEWEL_COLORS[self.m.gems.index((jx, jy)) % len(JEWEL_COLORS)]
            bb = math.sin(self.frame * 0.07 + jx * 1.3) * 2.2 * K
            sh = pygame.Surface((int(22 * K), int(8 * K)), pygame.SRCALPHA)
            pygame.draw.ellipse(sh, (0, 0, 0, 110), sh.get_rect())
            b.blit(sh, (cx_ - sh.get_width() / 2, cy_ + 9 * K))
            draw_jewel(b, cx_, cy_ - 4 * K + bb, col, 1.35)
            if (self.frame + jx * 7) % 50 < 8:                      # a glint now and then
                k_ = ((self.frame + jx * 7) % 50) / 8
                r_ = 7 * K * math.sin(math.pi * k_)
                gx0, gy0 = cx_ + 4 * K, cy_ - 10 * K + bb
                pygame.draw.aaline(b, (255, 255, 255), (gx0 - r_, gy0), (gx0 + r_, gy0))
                pygame.draw.aaline(b, (255, 255, 255), (gx0, gy0 - r_), (gx0, gy0 + r_))
        self._draw_lasers(b, laser_lv)
        for th, x, y, ang, scale, alpha, moving, tt in thief_draws:
            if scale <= 0.05 or alpha <= 5:
                continue
            spr = thief_sprite(ang, th.has_gold, th.tint, tt, moving)
            if scale != 1.0:
                spr = pygame.transform.rotozoom(spr, 0, scale)
            if alpha < 255:
                spr = spr.copy()
                spr.set_alpha(alpha)
            b.blit(spr, (x - spr.get_width() / 2, y - spr.get_height() / 2 + math.sin(self.frame * 0.1) * 1.2 * K))
        for x_, y_, a_, mv_ in gposes:
            gspr = guard_sprite(a_, t, mv_)
            b.blit(gspr, (x_ - gspr.get_width() / 2, y_ - gspr.get_height() / 2))
        if hud.get("guard_label"):                       # Phase 5: you're the guard
            self._draw_label(b, hud["guard_label"], gposes[0][0], gposes[0][1] - 44 * K, C["cone"], 255)
        for s_, a_ in zip(self.searches, sangs):
            tspr = turret_sprite(a_)
            b.blit(tspr, (s_.p[0] - tspr.get_width() / 2, s_.p[1] - tspr.get_height() / 2))
            if led_on:
                aa_circle(b, (255, 60, 70), (s_.p[0] - 5 * K, s_.p[1] + 5 * K), max(2, 2.5 * K))
        for jx_, jy_, col, age in self.jewel_fly:                  # jewel pocketed: spin up and vanish
            kk = age / 40
            draw_jewel(b, jx_, jy_ - 30 * K * ease_out_cubic(kk), col, 1.0 + 0.6 * kk, int(255 * (1 - kk)))
        if self.gem_fly > 0:
            m_ = thief_draws[-1]
            kk = ease_out_cubic(1 - self.gem_fly)
            draw_gem(b, lerp(gx_, m_[1], kk), lerp(gy_ - 6 * K, m_[2], kk), 1.15 * (1 - kk * 0.8))
        if neon:
            self._draw_neon(b, neon, neon_on)

        for x_, y_, a_, _ in gposes:
            if random.random() < 0.8:                              # dust motes in the torch beams
                a = a_ + random.uniform(-self.cone_half, self.cone_half) * 0.85
                d = random.uniform(0.25, 0.9) * self.cone_range
                px, py = x_ + math.cos(a) * d, y_ + math.sin(a) * d
                if not self._is_wall_px(px, py):
                    self.fx.mote(px, py, (255, 226, 160))
        self._draw_sparkles(b, gx_, gy_ - 6 * K + bob)
        self.fx.draw_additive(b)

        # ---- rings, bubbles, labels, alert ----------------------------------
        m_ = thief_draws[-1]
        if self.danger and m_[0].outcome is None and self.ep_age > 30:
            pulse = (math.sin(self.frame * 0.2) + 1) / 2
            rr = (27 + pulse * 5) * K
            ring = pygame.Surface((int(90 * K), int(90 * K)), pygame.SRCALPHA)
            c0 = ring.get_width() // 2
            for w_, a_ in ((int(7 * K), 50), (max(2, int(3 * K)), 210)):
                pygame.draw.circle(ring, (*C["danger"], int(a_ * (0.55 + 0.45 * pulse))), (c0, c0), int(rr), w_)
            b.blit(ring, (m_[1] - c0, m_[2] - c0))
        for th, x, y, ang, scale, alpha, mv, _ in thief_draws:
            if th.waiting and th.outcome is None and th.main and self.ep_age > 30:
                self._draw_wait_bubble(b, x, y - 40 * K)
            if th.label and th.outcome != "escape":
                self._draw_label(b, th.label, x, y - 44 * K, th.tint or C["thief"], alpha)
        if self.alert_age >= 0:
            self._draw_alert(b, self.alert_xy or (gpx, gpy))

        self.fx.draw_normal(b)

        # ---- post-processing --------------------------------------------------
        self._bloom(b)
        b.blit(self.vignette, (0, 0))
        if self.alert_age >= 0:
            pulse = (math.sin(self.alert_age * 0.16) + 1) / 2
            self.red_vig.set_alpha(int(100 + 130 * pulse))
            b.blit(self.red_vig, (0, 0))
        if self.timeout_age >= 0:
            grey = pygame.Surface((self.bw, self.bh), pygame.SRCALPHA)
            grey.fill((40, 44, 60, int(min(150, self.timeout_age * 6))))
            b.blit(grey, (0, 0))
        if self.fx.flash > 0.02:
            fl = pygame.Surface((self.bw, self.bh), pygame.SRCALPHA)
            fl.fill((*self.fx.flash_color, int(55 * self.fx.flash)))
            b.blit(fl, (0, 0))
        out = self._camera(b)
        self.fx.draw_texts(out)
        if self.fx.stamp:
            self.fx.stamp.draw(out, self.bw / 2, self.bh / 2 - 20 * K)
        if self.letterbox > 0.01:
            hbar = int(self.bh * 0.075 * self.letterbox)
            out.fill((0, 0, 0), (0, 0, self.bw, hbar))
            out.fill((0, 0, 0), (0, self.bh - hbar, self.bw, hbar))
        self._draw_badge(out, hud.get("badge"))
        if fade > 0:
            blk = pygame.Surface((self.bw, self.bh))
            blk.set_alpha(int(255 * min(1, fade)))
            out.blit(blk, (0, 0))
        ox, oy = self.fx.shake_offset()
        self.screen.fill((0, 0, 0))
        self.screen.blit(out, (ox, oy))
        self._draw_sidebar(hud)

    # ---- post ---------------------------------------------------------------
    def _draw_lasers(self, b, levels):
        for g_, (surf, _, p0, p1) in self.laser_glow.items():
            lv = levels.get(g_, 0.0)
            if lv <= 0.01:
                # off: a faint dotted guide so you can see where it will be
                n = 10
                for i in range(n):
                    if (i + self.frame // 6) % 2:
                        continue
                    a0 = (lerp(p0[0], p1[0], i / n), lerp(p0[1], p1[1], i / n))
                    a1 = (lerp(p0[0], p1[0], (i + 0.5) / n), lerp(p0[1], p1[1], (i + 0.5) / n))
                    pygame.draw.aaline(b, (110, 40, 56), a0, a1)
                continue
            wob = 1 + 0.25 * math.sin(self.frame * 0.9)
            for w_, col in ((max(3, int(7 * K * wob)), (255, 30, 60)), (max(2, int(3 * K)), (255, 120, 140)), (1, (255, 235, 240))):
                c = tuple(int(v * lv) for v in col)
                thick_line(b, c, p0, p1, w_) if w_ > 1 else pygame.draw.aaline(b, c, p0, p1)
            # sparks where the beam hits the emitters
            if random.random() < 0.35 * lv:
                ex, ey = (p0, p1)[random.random() < 0.5]
                self.fx.burst(ex, ey, 2, (255, 80, 110), speed=2 * K, life=14, size=1.6 * K)

    def _bloom(self, b):
        """Bright things bleed light: shrink, keep only the brightest, blur, add back.
        bloom_every > 1 (the web build) reuses the glow layer between redraws."""
        self._bloom_n = getattr(self, "_bloom_n", 0) + 1
        layer = getattr(self, "_bloom_layer", None)
        if layer is None or self._bloom_n % getattr(self, "bloom_every", 1) == 0:
            q = pygame.transform.smoothscale(b, (self.bw // 4, self.bh // 4))
            q.fill((120, 120, 120), special_flags=pygame.BLEND_RGB_SUB)
            e8 = pygame.transform.smoothscale(q, (self.bw // 12, self.bh // 12))
            q = pygame.transform.smoothscale(e8, (self.bw // 4, self.bh // 4))
            q.fill((210, 200, 190), special_flags=pygame.BLEND_RGB_MULT)
            layer = self._bloom_layer = pygame.transform.smoothscale(q, (self.bw, self.bh))
        b.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def _camera(self, b):
        if self.zoom < 1.003:
            return b
        z = self.zoom
        w, h = self.bw / z, self.bh / z
        fx_, fy_ = self.focus
        x = min(max(0, fx_ - w / 2), self.bw - w)
        y = min(max(0, fy_ - h / 2), self.bh - h)
        sub = b.subsurface(pygame.Rect(int(x), int(y), int(w), int(h)))
        return pygame.transform.smoothscale(sub, (self.bw, self.bh))

    # ---- small board pieces ----------------------------------------------
    def _neon_level(self):
        if self.hatch_u > 0.5:
            return 1.0
        f = self.frame % 240
        return 0.25 if f in (37, 38, 41, 150) else 1.0          # an occasional buzz-flicker

    def _draw_neon(self, b, rect, level):
        col = lerp_color((255, 70, 90), (70, 255, 170), self.hatch_u)
        word = "EXIT" if self.hatch_u > 0.5 else "LOCKED"
        size = max(9, int(rect.h * (1.1 if word == "EXIT" else 0.78)))
        white = fx.text("title", size, word, (255, 255, 255))
        tint = fx.text("title", size, word, col)
        x, y = rect.centerx - white.get_width() / 2, rect.centery - white.get_height() / 2
        if level > 0.5:
            g = fx.glow(tint, max(3, int(5 * K)), 2)
            b.blit(g, (x - (g.get_width() - white.get_width()) / 2, y - (g.get_height() - white.get_height()) / 2), special_flags=pygame.BLEND_ADD)
        b.blit(tint, (x, y))
        if level > 0.5:
            w2 = white.copy()
            w2.set_alpha(120)
            b.blit(w2, (x, y))

    def _draw_hatch(self, b):
        hx, hy = center(self.m.exit)
        u = self.hatch_u
        cl, op = self.hatch_closed, self.hatch_open
        pos = (hx - cl.get_width() / 2, hy - cl.get_height() / 2)
        if u < 0.98:
            b.blit(cl, pos)
        if u > 0.02:
            o = op.copy()
            o.set_alpha(int(255 * u))
            b.blit(o, pos)
            lid = pygame.Rect(0, 0, int(40 * K), max(2, int(18 * K * u)))
            lid.midbottom = (hx, hy - 22 * K)
            pygame.draw.rect(b, (70, 76, 98), lid, border_radius=3)
            pygame.draw.rect(b, (120, 128, 156), lid, 1, border_radius=3)
        lamp = (hx + 22 * K, hy - 22 * K)
        aa_circle(b, (20, 22, 30), lamp, 6 * K)
        aa_circle(b, lerp_color(C["door_locked"], C["door_open"], u), lamp, 4 * K)

    def _draw_rope(self, b):
        sx, sy = center(self.m.spawn)
        sway = math.sin(self.frame * 0.035) * 2.5 * K
        top = (sx, sy - T / 2 - 8 * K)
        bot = (sx + sway, sy - 4 * K)
        pygame.draw.line(b, (90, 64, 40), top, bot, max(2, int(4 * K)))
        pygame.draw.line(b, (170, 128, 84), (top[0] - 1, top[1]), (bot[0] - 1, bot[1]), 1)
        for i in range(1, 5):
            p = (lerp(top[0], bot[0], i / 5), lerp(top[1], bot[1], i / 5))
            pygame.draw.line(b, (60, 42, 26), (p[0] - 2, p[1] - 2), (p[0] + 2, p[1] + 1), 1)
        aa_circle(b, (120, 88, 56), bot, 4 * K)

    def _draw_god_rays(self, b, cx, cy):
        if not hasattr(self, "_rays_spr"):
            n = int(3.2 * T)
            s = pygame.Surface((n, n))
            s.fill((0, 0, 0))
            c = n / 2
            for i in range(10):
                a = i / 10 * math.tau
                w = 0.07 + 0.05 * (i % 3)
                pts = [(c, c), (c + math.cos(a - w) * c, c + math.sin(a - w) * c), (c + math.cos(a + w) * c, c + math.sin(a + w) * c)]
                pygame.draw.polygon(s, (70, 56, 20), pts)
            s = pygame.transform.smoothscale(pygame.transform.smoothscale(s, (n // 6, n // 6)), (n, n))
            fade = fx.radial_light(n // 2, (255, 255, 255), peak=1.0, power=1.4, add=1.0)
            s.blit(fade, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
            self._rays_spr = s
        r = pygame.transform.rotate(self._rays_spr, self.frame * 0.25)
        b.blit(r, (cx - r.get_width() / 2, cy - r.get_height() / 2), special_flags=pygame.BLEND_RGB_ADD)

    def _draw_sparkles(self, b, cx, cy):
        if not self.gold_present:
            return
        for i, (ox, oy) in enumerate(((-16, -14), (15, -8), (6, 14), (-12, 10))):
            k = ((math.sin(self.frame * 0.09 + i * 1.9) + 1) / 2) ** 3
            if k < 0.05:
                continue
            L = (3 + 8 * k) * K
            col = (int(255 * k), int(230 * k), int(150 * k))
            x, y = cx + ox * K, cy + oy * K
            pygame.draw.line(b, col, (x - L, y), (x + L, y), 1)
            pygame.draw.line(b, col, (x, y - L), (x, y + L), 1)

    def _draw_wait_bubble(self, b, x, y):
        w, h = int(34 * K), int(18 * K)
        bub = pygame.Surface((w + 4, h + int(8 * K)), pygame.SRCALPHA)
        pygame.draw.rect(bub, (230, 233, 242, 230), (2, 2, w, h), border_radius=h // 2)
        pygame.draw.polygon(bub, (230, 233, 242, 230), [(w // 2 - 3, h + 1), (w // 2 + 5, h + 1), (w // 2, h + int(7 * K))])
        for i in range(3):
            kk = (math.sin(self.frame * 0.22 - i * 0.9) + 1) / 2
            pygame.draw.circle(bub, (40, 50, 80), (2 + int(9 * K) + i * int(8 * K), 2 + h // 2 - int(kk * 2)), max(1, int(2 * K)))
        b.blit(bub, (x - w / 2, y - h / 2))

    def _draw_label(self, b, label, x, y, color, alpha):
        s = fx.text("ui_bold", max(9, int(12 * K)), label, (10, 12, 24))
        pill = pygame.Surface((s.get_width() + 14, s.get_height() + 4), pygame.SRCALPHA)
        pygame.draw.rect(pill, (*color, 235), pill.get_rect(), border_radius=9)
        pill.blit(s, (7, 2))
        pill.set_alpha(alpha)
        b.blit(pill, (x - pill.get_width() / 2, y - pill.get_height() / 2))

    def _draw_alert(self, b, pos):
        if pos is None:
            return
        kk = ease_out_back(min(1, self.alert_age / 12), 2.6)
        if not hasattr(self, "_alert_spr"):
            a = pygame.Surface((96, 96), pygame.SRCALPHA)
            pygame.draw.circle(a, (255, 230, 120), (48, 48), 42)
            pygame.draw.circle(a, (230, 40, 60), (48, 48), 36)
            pygame.draw.polygon(a, (230, 40, 60), [(30, 80), (48, 94), (52, 78)])
            ex = fx.text("title", 56, "!", (255, 255, 255))
            a.blit(ex, (48 - ex.get_width() / 2, 46 - ex.get_height() / 2))
            self._alert_spr = pygame.transform.smoothscale(a, (int(40 * K), int(40 * K)))
        spr = pygame.transform.rotozoom(self._alert_spr, math.sin(self.alert_age * 0.3) * 8 * max(0, 1 - self.alert_age / 40), max(0.01, kk))
        b.blit(spr, (pos[0] - spr.get_width() / 2 + 18 * K, pos[1] - 46 * K - spr.get_height() / 2))

    # ---- brain overlays ---------------------------------------------------
    def _qmap(self, state):
        key = tuple(state[2:])
        if getattr(self, "_qmap_key", None) != key:
            self._qmap_key = key
            self._qmap_val = {(x, y): self.qfunc((x, y) + key) for (x, y) in self.m.floor}
        return self._qmap_val

    def _draw_values(self, b, state):
        vals = {}
        qm = self._qmap(state)
        for (x, y) in self.m.floor:
            q = qm[(x, y)]
            if q.any():
                vals[(x, y)] = float(q.max())
        if not vals:
            return
        lo, hi = min(vals.values()), max(vals.values())
        span = (hi - lo) or 1
        cell = pygame.Surface((T - 4, T - 4), pygame.SRCALPHA)
        for (x, y), v in vals.items():
            cell.fill((*cmap(PLASMA, (v - lo) / span), 118))
            b.blit(cell, (x * T + 2, y * T + 2))
            label = f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"
            s = fx.text("ui_semi", max(9, int(11 * K)), label, (255, 255, 255))
            b.blit(s, (x * T + T - s.get_width() - 4, y * T + T - s.get_height() - 2))

    def _draw_policy(self, b, state):
        qm = self._qmap(state)
        for (x, y) in self.m.floor:
            q = qm[(x, y)]
            if not q.any():
                continue
            a = int(q.argmax())
            cx, cy = center((x, y))
            if a == cfg.WAIT:
                pygame.draw.circle(b, (255, 255, 255), (int(cx), int(cy)), int(7 * K), 2)
                continue
            dx, dy = cfg.ACTION_VEC[a]
            k = K
            tip = (cx + dx * 15 * k, cy + dy * 15 * k)
            sx, sy = -dy * 7 * k, dx * 7 * k
            thick_line(b, (255, 255, 255, 200), (cx - dx * 9 * k, cy - dy * 9 * k), (cx + dx * 4 * k, cy + dy * 4 * k), 4 * k)
            aa_poly(b, (255, 255, 255, 230), [tip, (cx + dx * 3 * k + sx, cy + dy * 3 * k + sy), (cx + dx * 3 * k - sx, cy + dy * 3 * k - sy)])

    def _draw_visits(self, b):
        v = np.log1p(self.visits.astype(np.float64))
        hi = v.max() or 1
        cell = pygame.Surface((T, T), pygame.SRCALPHA)
        for (x, y) in self.m.floor:
            kk = v[x, y] / hi
            cell.fill((*cmap(MAGMA, kk), int(40 + 130 * kk)))
            b.blit(cell, (x * T, y * T))

    def _draw_badge(self, out, badge):
        if not badge:
            return
        bt = fx.text("ui_bold", 11, badge, C["text"], spacing=2)
        br = pygame.Rect(0, 0, bt.get_width() + 22, 22)
        br.topright = (self.bw - 12, 12)
        pill = pygame.Surface(br.size, pygame.SRCALPHA)
        col = (200, 40, 60) if "REC" in badge else (16, 20, 40)
        pygame.draw.rect(pill, (*col, 215), pill.get_rect(), border_radius=11)
        pygame.draw.rect(pill, (*C["panel_line"], 255), pill.get_rect(), 1, border_radius=11)
        pill.blit(bt, (9, 4))
        if "REC" in badge and (self.frame // 20) % 2 == 0:
            pygame.draw.circle(pill, (255, 255, 255), (br.w - 14, 11), 4)
        out.blit(pill, br.topleft)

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
        x, y = X0 + 28, 20
        roomy = self.H >= 780
        t1 = fx.text("title", 46, "MIDNIGHT", C["text"])
        t2 = fx.text("title", 46, "HEIST", C["gold"])
        s.blit(t1, (x, y))
        g2 = fx.glow(t2, 6, 1)
        s.blit(g2, (x + t1.get_width(), y - 12), special_flags=pygame.BLEND_ADD)
        s.blit(t2, (x + t1.get_width() + 12, y))
        s.blit(fx.text("ui_semi", 12, hud.get("subtitle", self.title_sub), C["text_dim"], spacing=2), (x, y + 64))
        y += 98

        # ---- tonight ----
        self._section(s, "TONIGHT", x, y)
        y += 20
        s.blit(fx.text("title", 32, hud.get("night_title", f"NIGHT {hud.get('episode', 1)}"), C["text"]), (x, y))
        max_steps = hud.get("max_steps", 150)
        st = fx.text("ui_med", 14, f"STEP {hud.get('step', 0)} / {max_steps}", C["text_dim"])
        s.blit(st, (x + 324 - st.get_width(), y + 16))
        y += 46
        if hud.get("night_sub"):
            s.blit(fx.text("ui_semi", 11, hud["night_sub"], C["gold"], spacing=1), (x, y - 4))
            y += 16
        pygame.draw.rect(s, (24, 30, 54), (x, y, 324, 5), border_radius=3)
        frac = min(1, hud.get("step", 0) / max_steps)
        if frac > 0:
            pygame.draw.rect(s, C["thief"], (x, y, int(324 * frac), 5), border_radius=3)
        y += 14
        status, col = hud.get("status", ("SNEAKING", C["thief"]))
        stt = fx.text("ui_bold", 13, status, col, spacing=2)
        pill = pygame.Rect(x, y, stt.get_width() + 34, 28)
        pygame.draw.rect(s, tuple(int(c * 0.22) for c in col), pill, border_radius=14)
        pygame.draw.rect(s, col, pill, 1, border_radius=14)
        pulse = (math.sin(self.frame * 0.15) + 1) / 2
        aa_circle(s, lerp_color(col, (255, 255, 255), pulse * 0.4), (x + 15, y + 14), 4)
        s.blit(stt, (x + 26, y + 6))
        rt = fx.text("ui_semi", 14, f"RETURN {hud.get('ret', 0.0):+.2f}", C["text_dim"])
        s.blit(rt, (x + 324 - rt.get_width(), y + 6))
        y += 42

        # ---- brain ----
        if hud.get("ghosts"):
            self._section(s, hud.get("ghost_title", "GHOST RACE"), x, y)
            y += 24
            for label, colg, outcome in hud["ghosts"]:
                aa_circle(s, colg, (x + 8, y + 11), 6)
                s.blit(fx.text("ui_semi", 15, label, C["text"]), (x + 24, y + 1))
                oc = {"caught": ("BUSTED", C["bad"]), "escape": ("ESCAPED", C["good"]),
                      "timeout": ("TOO SLOW", C["meh"])}.get(outcome, ("SNEAKING", C["text_faint"]))
                ot = fx.text("ui_bold", 12, oc[0], oc[1], spacing=1)
                s.blit(ot, (x + 324 - ot.get_width(), y + 4))
                y += 30
            used = 30 * len(hud["ghosts"])
            for line in hud.get("blurb", []):
                s.blit(fx.text("ui", 12, line, C["text_dim"]), (x, y + 6))
                y += 18
                used += 18
            y += max(0, hud.get("ghost_pad", 158) - used)
            if "ghost_pad" in hud:
                y += 10
        if hud.get("rating"):                         # Phase 5: the AI grades your moves
            self._section(s, "THE AI RATES YOUR LAST MOVE", x, y)
            y += 22
            lab, colr, detail = hud["rating"]
            rt_ = fx.text("title", 26, lab, colr)
            s.blit(rt_, (x, y - 2))
            s.blit(fx.text("ui", 12, detail, C["text_dim"]), (x + rt_.get_width() + 12, y + 12))
            y += 38
            if hud.get("accuracy"):
                s.blit(fx.text("ui_semi", 12, hud["accuracy"], C["text_dim"]), (x, y))
                y += 24
        if not hud.get("ghosts") or hud.get("coach"):
            self._section(s, hud.get("q_title", "WHAT THE THIEF IS THINKING"), x, y)
            y += 24
            q, act = hud.get("q"), hud.get("action")
            if hud.get("brainless"):
                s.blit(fx.text("ui_semi", 14, "NO BRAIN YET. PICKING MOVES AT RANDOM.", C["text_dim"]), (x, y + 4))
                s.blit(fx.text("ui", 13, "Run  python train.py  to give it one.", C["text_faint"]), (x, y + 26))
            else:
                if q is not None:
                    qlo, qhi = float(np.min(q)), float(np.max(q))
                    qspan = (qhi - qlo) or 1.0
                for i in range(5):
                    ry = y + i * 30
                    chosen = i == act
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
                        aa_poly(s, ic, [(icx + dx * 7, icy + dy * 7), (icx - dx * 3 + sx_, icy - dy * 3 + sy_), (icx - dx * 3 - sx_, icy - dy * 3 - sy_)])
                    else:
                        pygame.draw.circle(s, ic, (icx, icy), 5, 2)
                    s.blit(fx.text("ui_semi" if chosen else "ui", 13, cfg.THIEF_ACTION_NAMES[i], C["text"] if chosen else C["text_dim"]), (x + 32, ry + 2))
                    bx0, bw = x + 104, 150
                    pygame.draw.rect(s, (24, 30, 54), (bx0, ry + 6, bw, 8), border_radius=4)
                    if q is not None:
                        v = float(q[i])
                        kk = (v - qlo) / qspan
                        colb = C["bad"] if v < -5 else (C["thief"] if kk > 0.999 else lerp_color((70, 84, 128), C["good"], kk))
                        pygame.draw.rect(s, colb, (bx0, ry + 6, max(6, int(kk * bw)), 8), border_radius=4)
                        vt = fx.text("ui_med", 13, f"{v:+.2f}", C["text"] if chosen else C["text_dim"])
                        s.blit(vt, (x + 320 - vt.get_width(), ry + 2))
            y += 5 * 30 + 4
            why = hud.get("why")
            if why:                                  # Phase 4: the linear brain can say WHY
                self._section(s, "WHY THAT MOVE  (BIGGEST REASONS)", x, y)
                y += 22
                big = max(abs(c) for _, c in why) or 1
                for name, c in why[:4]:
                    s.blit(fx.text("ui", 12, WHY_NAMES.get(name, name), C["text_dim"]), (x, y + 1))
                    bw = int(70 * abs(c) / big)
                    col = C["good"] if c > 0 else C["bad"]
                    pygame.draw.rect(s, (24, 30, 54), (x + 196, y + 5, 70, 8), border_radius=4)
                    pygame.draw.rect(s, col, (x + 196 + (70 - bw if c < 0 else 0), y + 5, max(3, bw), 8), border_radius=4)
                    vt = fx.text("ui_med", 12, f"{c:+.1f}", C["text"])
                    s.blit(vt, (x + 324 - vt.get_width(), y + 1))
                    y += 19
                y += 6

        # ---- the guard's brain (Phase 3) ----
        gq = hud.get("guard_q")
        if gq is not None:
            self._section(s, hud.get("gq_title", "WHAT THE GUARD IS THINKING"), x, y)
            y += 22
            glo, ghi = float(np.min(gq)), float(np.max(gq))
            gspan = (ghi - glo) or 1.0
            names_g = ["N", "S", "W", "E", "TURN"]
            cw = 324 // 5
            for i in range(5):
                cx0 = x + i * cw
                chosen = i == hud.get("guard_action")
                kk = (float(gq[i]) - glo) / gspan
                bh = max(3, int(kk * 34))
                col = C["cone"] if chosen else lerp_color((70, 70, 96), (190, 160, 90), kk)
                pygame.draw.rect(s, (24, 30, 54), (cx0 + 8, y, cw - 16, 34), border_radius=4)
                pygame.draw.rect(s, col, (cx0 + 8, y + 34 - bh, cw - 16, bh), border_radius=4)
                lt = fx.text("ui_bold" if chosen else "ui", 11, names_g[i], C["text"] if chosen else C["text_dim"])
                s.blit(lt, (cx0 + cw // 2 - lt.get_width() // 2, y + 38))
            y += 60

        # ---- security feed ----
        if roomy and gq is None and not hud.get("compact"):
            self._section(s, "SECURITY FEED", x, y)
            y += 22
            names = {"N": "NORTH", "E": "EAST", "S": "SOUTH", "W": "WEST"}
            many = len(self.guards) > 1 or len(self.searches) > 1
            rows = [(f"GUARD {i + 1}" if many else "GUARD", C["cone"],
                     f"{hud.get('guard_mode', 'PATROLLING')}  ·  FACING {names[cfg.DIR_NAME[g.d1]]}")
                    for i, g in enumerate(self.guards)]
            rows += [(f"SEARCHLIGHT {i + 1}" if many else "SEARCHLIGHT", C["search"],
                      f"SWEEPING  ·  FACING {names[cfg.DIR_NAME[s_.d1]]}") for i, s_ in enumerate(self.searches)]
            for g_ in sorted(self.lasers1):
                rows.append((f"LASER GRID {g_.upper()}", (255, 60, 90), "ARMED" if self.lasers1[g_] else "off"))
            if self.m.gems:
                left = len(self.jewels)
                rows.append(("JEWELS", JEWEL_COLORS[0], f"{len(self.m.gems) - left} OF {len(self.m.gems)} POCKETED  ·  +{cfg.R_GEM:g} EACH"))
            rows.append(("EXIT HATCH", C["door_open"] if self.hatch_u > 0.5 else C["door_locked"],
                         "OPEN" if self.hatch_u > 0.5 else "LOCKED  ·  NEEDS THE GOLD"))
            for name, colr, text_ in rows:
                aa_circle(s, colr, (x + 6, y + 8), 4)
                s.blit(fx.text("ui_bold", 11, name, C["text"], spacing=1), (x + 18, y + 1))
                vt = fx.text("ui", 12, text_, C["text_dim"])
                s.blit(vt, (x + 324 - vt.get_width(), y + 1))
                y += 22
            y += 8

        # ---- scoreboard ----
        if hud.get("match"):
            y = self._draw_match(s, hud["match"], x, y)
        else:
            self._section(s, "SCOREBOARD", x, y)
            y += 20
            sb = hud.get("score", {"escape": 0, "caught": 0, "timeout": 0, "history": []})
            for j, (key, lab, colx) in enumerate((("escape", "ESCAPED", C["good"]), ("caught", "BUSTED", C["bad"]), ("timeout", "TOO SLOW", C["meh"]))):
                s.blit(fx.text("title", 30, str(sb[key]), colx), (x + j * 112, y))
                s.blit(fx.text("ui_semi", 10, lab, C["text_faint"], spacing=1), (x + j * 112, y + 42))
            y += 62
            for j, o in enumerate(sb["history"][-26:]):
                aa_circle(s, {"escape": C["good"], "caught": C["bad"]}.get(o, C["meh"]), (x + 6 + j * 12.4, y + 5), 4)
            y += 20

        # ---- learning curve ----
        if self.curve and self.H - y > 150 and not hud.get("match"):
            self._section(s, self.curve_title, x, y)
            y += 20
            box = pygame.Rect(x, y, 324, 54)
            pygame.draw.rect(s, (14, 19, 38), box, border_radius=6)
            emax = max(c[0] for c in self.curve)
            pts = [(box.left + 6 + (e_ / emax) * (box.w - 12), box.bottom - 6 - w_ * (box.h - 12)) for e_, w_ in self.curve]
            if len(pts) > 1:
                area = pygame.Surface(s.get_size(), pygame.SRCALPHA)
                pygame.draw.polygon(area, (*C["thief"], 40), pts + [(pts[-1][0], box.bottom - 6), (pts[0][0], box.bottom - 6)])
                s.blit(area, (0, 0))
                pygame.draw.aalines(s, C["thief"], False, pts)
            if self.curve_mark is not None:
                mxp = box.left + 6 + min(1, self.curve_mark / emax) * (box.w - 12)
                pygame.draw.line(s, C["gold"], (mxp, box.top + 4), (mxp, box.bottom - 4), 1)
                lt = fx.text("ui_semi", 10, "THIS BRAIN" if emax >= 100 else "THIS GEN", C["gold"])
                s.blit(lt, (min(mxp + 4, box.right - lt.get_width() - 4), box.top + 4))
            s.blit(fx.text("ui", 10, "0", C["text_faint"]), (box.left + 4, box.bottom + 2))
            et = fx.text("ui", 10, f"{emax:,.0f} {'rounds' if emax < 100 else 'nights'}", C["text_faint"])
            s.blit(et, (box.right - et.get_width() - 2, box.bottom + 2))
            y += 74

        # ---- controls ----
        keys = hud.get("keys") or [("SPACE", "pause"), ("1-4", "speed"), ("N", "next"), ("M", "museum"), ("H", "values"),
                                   ("P", "policy"), ("V", "visits"), ("L", "light"), ("R", "rec"), ("ESC", "quit")]
        cx, cy = x, max(y, self.H - 90)
        for kname, lab in keys:
            on = len(kname) == 1 and (kname in self.overlays or kname in hud.get("keys_on", ()))
            kt = fx.text("ui_bold", 10, kname, C["text"])
            lt = fx.text("ui", 11, lab, C["thief"] if on else C["text_dim"])
            w = kt.get_width() + 10 + 5 + lt.get_width() + 12
            if cx + w > x + 330:
                cx, cy = x, cy + 26
            kr = pygame.Rect(cx, cy, kt.get_width() + 10, 18)
            pygame.draw.rect(s, (40, 70, 100) if on else (24, 30, 54), kr, border_radius=4)
            pygame.draw.rect(s, C["thief"] if on else C["panel_line"], kr, 1, border_radius=4)
            s.blit(kt, (kr.x + 5, kr.y + 3))
            s.blit(lt, (kr.right + 5, kr.y + 2))
            cx += w

    def _draw_match(self, s, m, x, y):
        """Phase 5: YOU 2 - 1 AI, one dot per night, best of 5."""
        self._section(s, m.get("title", "THE MATCH  ·  BEST OF 5"), x, y)
        y += 22
        you_c, ai_c = C["thief"], (255, 110, 180)
        s.blit(fx.text("ui_bold", 12, m.get("you_name", "YOU"), you_c, spacing=2), (x, y + 2))
        s.blit(fx.text("title", 44, str(m["you"]), you_c), (x, y + 16))
        an = fx.text("ui_bold", 12, m.get("ai_name", "THE AI"), ai_c, spacing=2)
        s.blit(an, (x + 324 - an.get_width(), y + 2))
        ta = fx.text("title", 44, str(m["ai"]), ai_c)
        s.blit(ta, (x + 324 - ta.get_width(), y + 16))
        dots = list(m["nights"]) + [None] * (m["best_of"] - len(m["nights"]))
        labels = m.get("labels") or []
        span = 324 - 2 * 64 if not labels else 324
        x0 = x + (64 if not labels else 0)
        for i, w in enumerate(dots):
            cx = x0 + span * (i + 0.5) / len(dots)
            cy = y + 40 if not labels else y + 74
            col = {"you": you_c, "ai": ai_c, "draw": C["meh"]}.get(w, (52, 60, 96))
            if w is None:
                pygame.draw.circle(s, col, (int(cx), cy), 8, 2)
            else:
                aa_circle(s, col, (cx, cy), 8)
            if i < len(labels):
                lt = fx.text("ui", 9, labels[i], C["text_faint"] if i != m.get("current") else C["text"])
                s.blit(lt, (cx - lt.get_width() / 2, cy + 13))
        y += 80 if not labels else 106
        for key in ("line", "line2"):
            if m.get(key):
                s.blit(fx.text("ui_semi", 12, m[key], C["text_dim"] if key == "line" else C["gold"]), (x, y))
                y += 20
        return y + 4

    # ======================================================================
    # Intro card
    # ======================================================================
    def _draw_intro(self, age):
        s = self.screen
        s.fill((3, 4, 10))
        if not hasattr(self, "_intro_bg"):
            self._intro_bg = pygame.transform.smoothscale(self.art.bg, (self.W, int(self.W * self.bh / self.bw)))
        bgs = self._intro_bg.copy()
        bgs.set_alpha(int(36 * min(1, age / 40)))
        s.blit(bgs, (0, (self.H - bgs.get_height()) / 2))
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
        gl = fx.glow(g2, 14, 1).copy()
        cx, cy = self.W / 2, self.H / 2 - 40
        v = int(120 * k)
        gl.fill((v, v, v, 255), special_flags=pygame.BLEND_RGBA_MULT)
        title.set_alpha(int(255 * k))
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
        if not hasattr(self, "_beam_intro"):
            self._beam_intro = pygame.Surface((620, self.H))
            self._beam_intro.fill((0, 0, 0))
            for i in range(210):
                k_ = (1 - abs(i - 105) / 105) ** 2 * 0.16
                pygame.draw.line(self._beam_intro, (int(255 * k_), int(224 * k_), int(140 * k_)), (i * 2, 0), (i * 2 + 160, self.H), 2)
        sweep = (age * 12) % (self.W + 700) - 420
        s.blit(self._beam_intro, (sweep, 0), special_flags=pygame.BLEND_ADD)

    # ======================================================================
    def present(self):
        pygame.display.flip()

    def frame_rgb(self) -> bytes:
        tobytes = getattr(pygame.image, "tobytes", None) or pygame.image.tostring
        return tobytes(self.screen, "RGB")
