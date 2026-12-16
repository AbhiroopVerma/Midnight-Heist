"""
art.py: bakes the museum ONCE at startup.

Floors (parquet / marble / steel, generated with numpy noise), ambient occlusion,
2.5D walls with wallpaper + wainscoting, procedural paintings in gilded frames,
picture lights, brass sconces, moonlit arched windows, classical columns,
marble statues, the vault, rugs, and a static light map for all of it.

Nothing here runs per frame, so it can afford to be fancy.
"""
from __future__ import annotations

import math
import random

import numpy as np
import pygame

import config as cfg
import fx

C = cfg.C


# --------------------------------------------------------------------------
# numpy helpers (arrays are (w, h, ...) to match pygame.surfarray)
# --------------------------------------------------------------------------
def _to_surface(arr):
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    s = pygame.Surface(arr.shape[:2])
    pygame.surfarray.blit_array(s, arr)
    return s


def value_noise(w, h, cell, rng):
    """Smooth random noise in [0,1]: random grid, smooth-scaled up."""
    sw, sh = max(2, w // cell + 2), max(2, h // cell + 2)
    small = (rng.random((sw, sh)) * 255).astype(np.uint8)
    s = _to_surface(np.stack([small] * 3, -1))
    big = pygame.transform.smoothscale(s, (w, h))
    return pygame.surfarray.array3d(big)[:, :, 0].astype(np.float32) / 255


def fbm(w, h, rng, cells=(64, 24, 9), weights=(0.5, 0.32, 0.18)):
    return sum(wt * value_noise(w, h, c, rng) for c, wt in zip(cells, weights))


def blur_mask(mask, factor):
    """Cheap blur of a (w,h) float mask in [0,1]."""
    w, h = mask.shape
    s = _to_surface(np.stack([mask * 255] * 3, -1))
    s = pygame.transform.smoothscale(s, (max(1, w // factor), max(1, h // factor)))
    s = pygame.transform.smoothscale(s, (w, h))
    return pygame.surfarray.array3d(s)[:, :, 0].astype(np.float32) / 255


def premul_light(alpha, color, add):
    """(w,h) intensity in [0,1] -> premultiplied light surface (see fx.radial_light)."""
    w, h = alpha.shape
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    rgb = pygame.surfarray.pixels3d(surf)
    for i in range(3):
        rgb[..., i] = np.clip(color[i] * alpha * add, 0, 255).astype(np.uint8)
    del rgb
    a = pygame.surfarray.pixels_alpha(surf)
    a[:] = np.clip(255 * alpha, 0, 255).astype(np.uint8)
    del a
    return surf


# --------------------------------------------------------------------------
# Floors
# --------------------------------------------------------------------------
def parquet(w, h, T, rng):
    xs, ys = np.mgrid[0:w, 0:h].astype(np.float32)
    ph = max(6, T // 4)                                       # plank height
    L = T * 1.55                                              # plank length
    row = (ys // ph).astype(np.int32)
    off = (row * 0.618 * L) % L
    pid = ((xs + off) // L).astype(np.int64) + row * 1000
    h1 = (np.sin(pid * 12.9898) * 43758.5453) % 1.0           # per-plank random
    h2 = (np.sin(pid * 78.233) * 12543.123) % 1.0
    n = fbm(w, h, rng, cells=(40, 12, 4))
    grain = 0.5 + 0.5 * np.sin(xs * (0.11 + 0.05 * h2) + h1 * 20 + n * 7 + ys * 0.6)
    base = np.array([96, 60, 34], np.float32)
    tint = 0.78 + 0.34 * h1
    col = base[None, None, :] * (tint * (0.86 + 0.16 * grain) + 0.08 * n)[..., None]
    gap_y = (ys % ph) < 1
    gap_x = ((xs + off) % L) < 1.2
    col[gap_y | gap_x] *= 0.45
    return col


def marble(w, h, T, rng):
    xs, ys = np.mgrid[0:w, 0:h].astype(np.float32)
    tile = ((xs // T).astype(int) + (ys // T).astype(int)) % 2
    n = fbm(w, h, rng, cells=(90, 30, 10))
    v = np.abs(np.sin((xs * 0.55 + ys * 0.35) / T * 5 + n * 9))
    vein = np.clip(1 - v * 7, 0, 1) ** 1.5
    light = np.array([158, 156, 156], np.float32)
    dark = np.array([58, 62, 78], np.float32)
    col = np.where(tile[..., None] == 0, light, dark)
    col = col * (0.88 + 0.16 * n[..., None])
    col = col + np.where(tile[..., None] == 0, -34, 40) * vein[..., None]
    sheen = np.clip(np.sin((xs + ys) / (T * 2.3)) * 0.5 + 0.5, 0, 1) ** 6 * 18
    col = col + sheen[..., None]
    grout = ((xs % T) < 1) | ((ys % T) < 1)
    col[grout] *= 0.6
    return col


def steel(w, h, T, rng):
    xs, ys = np.mgrid[0:w, 0:h].astype(np.float32)
    P = max(8.0, T / 4.8)
    cx, cy = xs % P - P / 2, ys % P - P / 2
    flip = (((xs // P) + (ys // P)) % 2).astype(bool)
    a, b = np.where(flip, cx, cy), np.where(flip, cy, cx)
    lozenge = np.clip(1 - (np.abs(a) / (P * 0.42) + np.abs(b) / (P * 0.12)), 0, 1)
    brushed = value_noise(w, h, 3, rng) * 0.5 + value_noise(w, h, 30, rng) * 0.5
    base = np.array([62, 68, 82], np.float32)
    col = base * (0.82 + 0.22 * brushed)[..., None] + (lozenge * 46)[..., None]
    seam = ((xs % T) < 1.5) | ((ys % T) < 1.5)
    col[seam] *= 0.55
    return col


def carpet(w, h, T, rng):
    """Library carpet: deep green wool with a faint diamond weave."""
    xs, ys = np.mgrid[0:w, 0:h].astype(np.float32)
    n = value_noise(w, h, 3, rng) * 0.6 + value_noise(w, h, 40, rng) * 0.4
    P = T / 2
    u, v = xs % P - P / 2, ys % P - P / 2
    diamond = np.clip(1 - np.abs(np.abs(u) + np.abs(v) - P * 0.4) / 1.5, 0, 1)
    base = np.array([30, 58, 46], np.float32)
    col = base * (0.8 + 0.3 * n)[..., None] + (diamond * 12)[..., None] * np.array([1.0, 0.9, 0.5])
    return col


def stone_cap(w, h, T, rng):
    """Wall tops: dark slate blocks with mortar lines."""
    xs, ys = np.mgrid[0:w, 0:h].astype(np.float32)
    bh = max(6, T // 4)
    bw = T * 0.75
    row = (ys // bh).astype(np.int32)
    off = (row % 2) * bw / 2
    bid = ((xs + off) // bw).astype(np.int64) + row * 997
    hsh = (np.sin(bid * 12.9898) * 43758.5453) % 1.0
    n = value_noise(w, h, 5, rng)
    base = np.array([58, 62, 86], np.float32)
    col = base * (0.86 + 0.18 * hsh + 0.10 * n)[..., None]
    mortar = ((ys % bh) < 1.2) | (((xs + off) % bw) < 1.2)
    col[mortar] *= 0.55
    return col


def rug(surf, rect, rng, T):
    r = pygame.Rect(rect)
    k = T / 64
    pygame.draw.rect(surf, (20, 8, 10), r.inflate(int(6 * k), int(6 * k)), border_radius=int(4 * k))
    pygame.draw.rect(surf, (104, 22, 34), r)
    pygame.draw.rect(surf, (30, 36, 70), r.inflate(-int(10 * k), -int(10 * k)))
    pygame.draw.rect(surf, (182, 140, 70), r.inflate(-int(10 * k), -int(10 * k)), max(1, int(2 * k)))
    inner = r.inflate(-int(22 * k), -int(22 * k))
    pygame.draw.rect(surf, (120, 28, 40), inner)
    cx, cy = inner.center
    for i in range(4, 0, -1):
        d = i * 7 * k
        col = [(182, 140, 70), (30, 36, 70), (150, 40, 52), (220, 180, 110)][i % 4]
        pygame.draw.polygon(surf, col, [(cx, cy - d), (cx + d * 1.6, cy), (cx, cy + d), (cx - d * 1.6, cy)])
    for x in range(r.left + 2, r.right - 2, max(3, int(4 * k))):        # fringe
        pygame.draw.line(surf, (200, 180, 140), (x, r.top - int(4 * k)), (x, r.top - int(1 * k)), 1)
        pygame.draw.line(surf, (200, 180, 140), (x, r.bottom + int(1 * k)), (x, r.bottom + int(4 * k)), 1)
    tex = pygame.Surface(r.size, pygame.SRCALPHA)
    for _ in range(int(r.w * r.h / 30)):
        tex.set_at((rng.randrange(r.w), rng.randrange(r.h)), (0, 0, 0, 40))
    surf.blit(tex, r.topleft)


# --------------------------------------------------------------------------
# Paintings
# --------------------------------------------------------------------------
def painting(w, h, rng):
    """A tiny procedural masterpiece, supersampled."""
    S = 4
    W, H = w * S, h * S
    s = pygame.Surface((W, H))
    kind = rng.choice(["landscape", "sunset", "portrait", "abstract", "sea", "night"])
    if kind in ("landscape", "sunset", "sea", "night"):
        top = {"landscape": (90, 140, 200), "sunset": (250, 140, 70), "sea": (110, 160, 210),
               "night": (16, 24, 60)}[kind]
        bot = {"landscape": (220, 220, 200), "sunset": (120, 50, 110), "sea": (230, 210, 170),
               "night": (60, 70, 120)}[kind]
        for y in range(H):
            t = y / H
            s.fill(tuple(int(a + (b - a) * t) for a, b in zip(top, bot)), (0, y, W, 1))
        sun = (255, 230, 150) if kind != "night" else (240, 240, 220)
        pygame.draw.circle(s, sun, (int(W * rng.uniform(0.2, 0.8)), int(H * rng.uniform(0.2, 0.45))), int(H * 0.12))
        if kind == "sea":
            for i in range(5):
                y = int(H * (0.6 + i * 0.08))
                pygame.draw.rect(s, (40 + i * 12, 80 + i * 10, 140 + i * 8), (0, y, W, H))
        else:
            for layer in range(3):
                pts = [(0, H)]
                base = H * (0.55 + layer * 0.12)
                for i in range(7):
                    pts.append((W * i / 6, base - rng.uniform(0, H * 0.25)))
                pts.append((W, H))
                shade = [(70, 90, 120), (50, 80, 70), (30, 50, 40)][layer]
                if kind == "sunset":
                    shade = [(110, 50, 80), (70, 30, 60), (40, 18, 40)][layer]
                if kind == "night":
                    shade = [(30, 36, 70), (20, 26, 50), (10, 14, 30)][layer]
                pygame.draw.polygon(s, shade, pts)
    elif kind == "portrait":
        s.fill((30, 24, 20))
        bg = (rng.randint(40, 80), rng.randint(30, 60), rng.randint(20, 40))
        pygame.draw.ellipse(s, bg, (W * 0.1, H * 0.05, W * 0.8, H * 0.95))
        pygame.draw.ellipse(s, (20, 20, 30), (W * 0.18, H * 0.62, W * 0.64, H * 0.6))
        pygame.draw.ellipse(s, (226, 190, 160), (W * 0.36, H * 0.22, W * 0.28, H * 0.42))
        pygame.draw.ellipse(s, (60, 40, 30), (W * 0.33, H * 0.12, W * 0.34, H * 0.22))
    else:
        s.fill((rng.randint(150, 220), rng.randint(40, 90), rng.randint(40, 70)))
        y = 0
        for _ in range(3):
            hh = rng.uniform(0.2, 0.4) * H
            col = (rng.randint(20, 240), rng.randint(20, 200), rng.randint(40, 200))
            pygame.draw.rect(s, col, (W * 0.08, y + H * 0.06, W * 0.84, hh - H * 0.06), border_radius=S * 2)
            y += hh
    return pygame.transform.smoothscale(s, (w, h))


# --------------------------------------------------------------------------
# The bake
# --------------------------------------------------------------------------
class MuseumArt:
    """bg: the museum (drawn first, gets darkened by the night)
    static_light: premultiplied light map (moonlight, picture lights, sconces)
    glow: things that shine by themselves (window glass, bulbs), drawn AFTER darkness"""

    def __init__(self, museum, T, seed=7):
        self.m, self.T = museum, T
        self.k = T / 64
        rng = np.random.default_rng(seed)
        prng = random.Random(seed)
        w, h = museum.w * T, museum.h * T
        self.w, self.h = w, h
        self.F = int(T * 0.5)                         # height of a wall's front face

        # ---- floor materials ----------------------------------------------
        codes = {"marble": 0, "steel": 1, "parquet": 2, "carpet": 3}
        zone = np.full((w, h), 2, np.int8)
        for name, x0, y0, x1, y1 in reversed(museum.spec["zones"]):
            zone[x0 * T:(x1 + 1) * T, y0 * T:(y1 + 1) * T] = codes[name]
        floor = parquet(w, h, T, rng)
        for name, fn in (("marble", marble), ("steel", steel), ("carpet", carpet)):
            if (zone == codes[name]).any():
                floor = np.where((zone == codes[name])[..., None], fn(w, h, T, rng), floor)
        self.zone = zone
        special = set(museum.columns) | set(museum.statues) | set(museum.shelves) | set(museum.turrets)
        capmask = np.zeros((w, h), bool)
        wallmask = np.zeros((w, h), np.float32)
        for (x, y) in museum.walls:
            if (x, y) not in special:
                capmask[x * T:(x + 1) * T, y * T:(y + 1) * T] = True
                wallmask[x * T:(x + 1) * T, y * T:(y + 1) * T] = 1
            elif (x, y) in museum.shelves:
                wallmask[x * T:(x + 1) * T, y * T:(y + 1) * T] = 0.8

        # ---- ambient occlusion from walls (soft contact shadows) -----------
        ao = 0.55 * blur_mask(wallmask, max(2, T // 5)) + 0.45 * blur_mask(wallmask, max(2, T // 14))
        floor *= (1 - 0.62 * np.clip(ao * 1.6, 0, 1))[..., None]
        floor = np.where(capmask[..., None], stone_cap(w, h, T, rng), floor)
        self.bg = _to_surface(floor).convert()

        # rugs (before walls so walls overlap their edges)
        for rx0, ry0, rx1, ry1 in museum.spec.get("rugs", []):
            rr = pygame.Rect(rx0 * T + T // 4, ry0 * T + T // 4, (rx1 - rx0 + 1) * T - T // 2, (ry1 - ry0 + 1) * T - T // 2)
            rug(self.bg, rr, prng, T)

        self.static_light = pygame.Surface((w, h), pygame.SRCALPHA)
        self.glow = pygame.Surface((w, h), pygame.SRCALPHA)
        self.paintings = []
        self._draw_walls(prng)
        self._draw_shelves(prng)
        self._draw_columns()
        self._draw_statues(prng)
        self._draw_search_base()
        self._draw_laser_rails()
        self._skylight_light()
        # cut the glow layer into small pieces so drawing it each frame is cheap
        self.glow_pieces = []
        mask = pygame.mask.from_surface(self.glow)
        for r in mask.get_bounding_rects():
            self.glow_pieces.append((self.glow.subsurface(r).copy(), r.topleft))

    # ---- helpers -----------------------------------------------------------
    def _wall(self, x, y):
        return (x, y) in self.m.walls or not (0 <= x < self.m.w and 0 <= y < self.m.h)

    def _is_column(self, x, y):
        return (x, y) in self.m.columns

    def _special(self, x, y):
        return (x, y) in self.m.columns or (x, y) in self.m.statues or (x, y) in self.m.shelves or (x, y) in self.m.turrets

    def _add_light(self, surf, cx, cy):
        self.static_light.blit(surf, (cx - surf.get_width() / 2, cy - surf.get_height() / 2),
                               special_flags=pygame.BLEND_RGBA_ADD)

    # ---- walls -------------------------------------------------------------
    def _wallpaper(self, w, h):
        xs, ys = np.mgrid[0:w, 0:h].astype(np.float32)
        P = max(8, int(12 * self.k))
        u, v = xs % P - P / 2, (ys + (xs // P % 2) * P / 2) % P - P / 2
        motif = np.clip(1 - (np.abs(u) + np.abs(v)) / (P * 0.32), 0, 1)
        ring = np.clip(1 - np.abs(np.abs(u) + np.abs(v) - P * 0.42) / 1.2, 0, 1)
        base = np.array([22, 56, 66], np.float32)
        col = base[None, None] + (motif * 18 + ring * 22)[..., None] * np.array([0.6, 1.0, 1.0])
        return _to_surface(col)

    def _draw_walls(self, rng):
        T, F, k, bg = self.T, self.F, self.k, self.bg
        paper = self._wallpaper(T, F)
        top_light = pygame.Surface((T, T), pygame.SRCALPHA)
        window_i = 0
        for (x, y) in sorted(self.m.walls, key=lambda p: (p[1], p[0])):
            if self._special(x, y):
                continue
            face = not self._wall(x, y + 1)
            top_h = T - F if face else T
            X, Y = x * T, y * T
            # roof / top face: dark slate with fine texture and a lit rim
            top = pygame.Rect(X, Y, T, top_h)
            rim = (104, 114, 156)
            lw = max(2, int(3 * k))
            if not self._wall(x, y - 1):
                pygame.draw.line(bg, rim, top.topleft, (top.right - 1, top.top), lw)
            if not self._wall(x - 1, y):
                pygame.draw.line(bg, rim, top.topleft, (top.left, top.bottom - 1), lw)
            if not self._wall(x + 1, y):
                pygame.draw.line(bg, (18, 20, 34), (top.right - 1, top.top), (top.right - 1, top.bottom - 1), lw)
            if not face:
                continue
            # front face: crown moulding / wallpaper / chair rail / wainscot / baseboard
            fy = Y + T - F
            bg.blit(paper, (X, fy))
            pygame.draw.line(bg, (120, 104, 80), (X, fy), (X + T - 1, fy), max(1, int(2 * k)))
            pygame.draw.line(bg, (12, 14, 22), (X, fy + int(2 * k)), (X + T - 1, fy + int(2 * k)), 1)
            ws = fy + int(F * 0.56)
            bg.fill((58, 36, 24), (X, ws, T, Y + T - ws))
            pr = pygame.Rect(X + int(6 * k), ws + int(4 * k), T - int(12 * k), Y + T - ws - int(9 * k))
            pygame.draw.rect(bg, (78, 50, 32), pr)
            pygame.draw.rect(bg, (96, 66, 42), pr, 1)
            pygame.draw.line(bg, (40, 24, 16), (pr.left, pr.bottom), (pr.right, pr.bottom), 1)
            pygame.draw.line(bg, (176, 132, 70), (X, ws), (X + T - 1, ws), max(1, int(2 * k)))
            pygame.draw.line(bg, (14, 10, 10), (X, Y + T - 2), (X + T - 1, Y + T - 2), max(2, int(3 * k)))
            # what hangs on this wall?
            if y == 0 and 0 < x < self.m.w - 1 and (x, 1) != self.m.exit and window_i % 3 == 1:
                self._window(X, fy)
            elif (x, y + 1) == self.m.exit:
                plate = pygame.Rect(X + int(5 * k), fy + int(5 * k), T - int(10 * k), F - int(12 * k))
                pygame.draw.rect(bg, (10, 10, 16), plate.inflate(int(4 * k), int(4 * k)), border_radius=int(4 * k))
                pygame.draw.rect(bg, (60, 64, 80), plate.inflate(int(4 * k), int(4 * k)), 1, border_radius=int(4 * k))
                self.neon_rect = plate
            elif self._is_vault_face(x, y):
                self._vault_face(X, fy)
            elif 0 < x < self.m.w - 1 and rng.random() < 0.62:
                self._painting(X, fy, rng)
            elif 0 < x < self.m.w - 1 and rng.random() < 0.5:
                self._sconce(X, fy)
            if y == 0:
                window_i += 1

    def _is_vault_face(self, x, y):
        """Walls standing right above the steel vault floor get hazard stripes."""
        T = self.T
        if not (0 <= y + 1 < self.m.h):
            return False
        return self.zone[x * T + T // 2, (y + 1) * T + T // 2] == 1

    def _vault_face(self, X, fy):
        T, F, k = self.T, self.F, self.k
        band = pygame.Rect(X, fy + int(3 * k), T, F - int(6 * k))
        stripes = pygame.Surface(band.size, pygame.SRCALPHA)
        stripes.fill((24, 24, 28))
        step = max(6, int(10 * k))
        for i in range(-band.h, band.w + band.h, step):
            pygame.draw.polygon(stripes, (210, 160, 30), [(i, 0), (i + step // 2, 0), (i + step // 2 - band.h, band.h), (i - band.h, band.h)])
        self.bg.blit(stripes, band.topleft)
        plate = pygame.Rect(0, 0, int(T * 0.62), int(F * 0.5))
        plate.center = band.center
        pygame.draw.rect(self.bg, (50, 54, 66), plate, border_radius=int(3 * k))
        t = fx.text("title", max(9, int(13 * k)), "VAULT", (230, 190, 70))
        self.bg.blit(t, (plate.centerx - t.get_width() / 2, plate.centery - t.get_height() / 2))

    def _painting(self, X, fy, rng):
        T, F, k = self.T, self.F, self.k
        pw = int(T * rng.choice([0.52, 0.62, 0.72]))
        ph = int(F * 0.62)
        r = pygame.Rect(0, 0, pw, ph)
        r.center = (X + T // 2 + rng.randint(-int(4 * k), int(4 * k)), fy + int(F * 0.46))
        fr = r.inflate(int(6 * k), int(6 * k))
        pygame.draw.rect(self.bg, (8, 6, 6), fr.move(int(2 * k), int(2 * k)))        # drop shadow
        pygame.draw.rect(self.bg, (176, 128, 52), fr)
        pygame.draw.rect(self.bg, (232, 196, 110), fr, 1)
        pygame.draw.line(self.bg, (110, 76, 30), fr.bottomleft, fr.bottomright, 1)
        pygame.draw.rect(self.bg, (60, 40, 20), r.inflate(2, 2))
        self.bg.blit(painting(r.w, r.h, rng), r.topleft)
        bar = pygame.Rect(0, 0, int(pw * 0.5), max(2, int(3 * k)))                    # picture light
        bar.midbottom = (fr.centerx, fr.top - 1)
        pygame.draw.rect(self.bg, (190, 160, 90), bar, border_radius=2)
        self.paintings.append(fr)
        L = fx.radial_light(int(T * 0.62), (255, 214, 150), peak=0.62, power=1.4, add=0.42)
        L = pygame.transform.smoothscale(L, (L.get_width(), int(L.get_height() * 0.7)))
        self._add_light(L, fr.centerx, fr.centery)
        L2 = fx.radial_light(int(T * 0.7), (255, 200, 140), peak=0.30, power=1.6, add=0.25)
        self._add_light(L2, fr.centerx, fy + F + T * 0.25)

    def _sconce(self, X, fy):
        T, F, k = self.T, self.F, self.k
        cx, cy = X + T // 2, fy + int(F * 0.42)
        pygame.draw.rect(self.bg, (120, 92, 50), (cx - int(4 * k), cy - int(2 * k), int(8 * k), int(12 * k)), border_radius=3)
        pygame.draw.ellipse(self.glow, (255, 226, 160, 255), (cx - int(5 * k), cy - int(9 * k), int(10 * k), int(9 * k)))
        pygame.draw.ellipse(self.glow, (255, 250, 220, 255), (cx - int(2 * k), cy - int(7 * k), int(4 * k), int(5 * k)))
        self._add_light(fx.radial_light(int(T * 0.5), (255, 200, 120), peak=0.8, power=1.2, add=0.7), cx, cy)
        self._add_light(fx.radial_light(int(T * 1.25), (255, 186, 110), peak=0.42, power=1.6, add=0.32), cx, fy + F + T * 0.35)

    def _window(self, X, fy):
        """Tall arched window in the north wall, with a moonbeam falling into the room."""
        T, F, k = self.T, self.F, self.k
        r = pygame.Rect(0, 0, int(T * 0.5), F - int(6 * k))
        r.midbottom = (X + T // 2, fy + F - int(4 * k))
        g = pygame.Surface(r.size, pygame.SRCALPHA)
        for yy in range(r.h):
            t = yy / max(1, r.h - 1)
            g.fill((int(30 + 40 * t), int(52 + 60 * t), int(110 + 80 * t), 255), (0, yy, r.w, 1))
        mask = pygame.Surface(r.size, pygame.SRCALPHA)
        pygame.draw.rect(mask, (255, 255, 255, 255), (0, r.w // 2, r.w, r.h - r.w // 2))
        pygame.draw.ellipse(mask, (255, 255, 255, 255), (0, 0, r.w, r.w))
        g.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        pygame.draw.line(g, (20, 22, 36, 255), (r.w // 2, 0), (r.w // 2, r.h), max(1, int(2 * k)))
        pygame.draw.line(g, (20, 22, 36, 255), (0, int(r.h * 0.55)), (r.w, int(r.h * 0.55)), max(1, int(2 * k)))
        pygame.draw.circle(g, (230, 240, 255, 255), (int(r.w * 0.7), int(r.h * 0.25)), max(2, int(3 * k)))
        frame = r.inflate(int(6 * k), int(6 * k))
        pygame.draw.rect(self.bg, (16, 16, 26), frame, border_radius=int(r.w * 0.5))
        self.glow.blit(g, r.topleft)
        # the moonbeam: a soft slanted shaft of light on the floor
        L = int(T * 2.6)
        beam = pygame.Surface((L, L), pygame.SRCALPHA)
        x0 = L * 0.18
        pygame.draw.polygon(beam, (255, 255, 255, 255), [(x0, 0), (x0 + r.w * 1.1, 0), (x0 + r.w * 1.1 + L * 0.42, L), (x0 + L * 0.42 - r.w * 0.1, L)])
        beam = pygame.transform.smoothscale(pygame.transform.smoothscale(beam, (L // 6, L // 6)), (L, L))
        xs, ys = np.mgrid[0:L, 0:L].astype(np.float32)
        fade = np.clip(1 - ys / L, 0, 1) ** 1.3 * 0.55
        shaft = premul_light(fade, C["moon"], 0.55)
        beam.blit(shaft, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self.static_light.blit(beam, (r.centerx - x0 - r.w * 0.55, fy + F), special_flags=pygame.BLEND_RGBA_ADD)

    # ---- bookshelves -----------------------------------------------------------
    def _draw_shelves(self, rng):
        T, F, k, bg = self.T, self.F, self.k, self.bg
        spines = [(120, 30, 36), (36, 70, 52), (34, 48, 96), (110, 74, 34), (150, 120, 60),
                  (80, 30, 70), (40, 40, 44), (160, 140, 110), (60, 90, 110)]
        for (x, y) in sorted(self.m.shelves, key=lambda p: (p[1], p[0])):
            X, Y = x * T, y * T
            face = not self._wall(x, y + 1)
            top_h = T - F if face else T
            top = pygame.Rect(X, Y, T, top_h)
            bg.fill((56, 34, 20), top)                                   # shelf top: books seen from above
            inner = top.inflate(-int(6 * k), -int(6 * k))
            if inner.h > 2:
                bx = inner.left
                while bx < inner.right:
                    bw = rng.randint(max(2, int(3 * k)), max(3, int(6 * k)))
                    col = rng.choice(spines)
                    bg.fill(tuple(int(c * 0.75) for c in col), (bx, inner.top, min(bw, inner.right - bx), inner.h))
                    bx += bw + 1
                mid = inner.top + inner.h // 2
                pygame.draw.line(bg, (40, 24, 14), (inner.left, mid), (inner.right, mid), max(1, int(2 * k)))
            pygame.draw.rect(bg, (90, 58, 34), top, max(2, int(3 * k)))
            if not self._wall(x - 1, y):
                pygame.draw.line(bg, (140, 100, 64), top.topleft, (top.left, top.bottom - 1), max(1, int(2 * k)))
            if not face:
                continue
            fy = Y + T - F                                                # front face: rows of spines
            bg.fill((44, 26, 14), (X, fy, T, F))
            for row in range(2):
                ry0 = fy + int(3 * k) + row * (F // 2)
                rh = F // 2 - int(5 * k)
                bx = X + int(3 * k)
                while bx < X + T - int(3 * k):
                    bw = rng.randint(max(3, int(4 * k)), max(4, int(8 * k)))
                    bh = rh - rng.randint(0, max(1, int(4 * k)))
                    col = rng.choice(spines)
                    r = pygame.Rect(bx, ry0 + (rh - bh), min(bw, X + T - int(3 * k) - bx), bh)
                    bg.fill(col, r)
                    if r.w > 3 and rng.random() < 0.6:
                        pygame.draw.line(bg, (210, 176, 90), (r.left + 1, r.top + r.h // 3), (r.right - 2, r.top + r.h // 3), 1)
                    pygame.draw.line(bg, tuple(min(255, c + 40) for c in col), r.topleft, (r.left, r.bottom - 1), 1)
                    bx += bw
                pygame.draw.line(bg, (96, 62, 36), (X, ry0 + rh + 1), (X + T, ry0 + rh + 1), max(2, int(3 * k)))
            pygame.draw.line(bg, (14, 8, 4), (X, Y + T - 2), (X + T - 1, Y + T - 2), max(2, int(3 * k)))
            if rng.random() < 0.18:                                        # a reading lamp on the shelf
                cx, cy = X + T // 2, fy - int(2 * k)
                pygame.draw.ellipse(self.glow, (255, 220, 150, 255), (cx - int(5 * k), cy - int(4 * k), int(10 * k), int(6 * k)))
                self._add_light(fx.radial_light(int(T * 1.1), (255, 196, 120), peak=0.45, power=1.5, add=0.35), cx, fy + F + T * 0.3)

    # ---- columns, statues, searchlight base -----------------------------------
    def _draw_columns(self):
        T, k = self.T, self.k
        for (x, y) in self.m.columns:
            X, Y = x * T, y * T
            cx = X + T // 2
            sh = pygame.Surface((T, T // 2), pygame.SRCALPHA)
            pygame.draw.ellipse(sh, (0, 0, 0, 120), sh.get_rect())
            self.bg.blit(sh, (X + int(6 * k), Y + T - T // 3))
            base = pygame.Rect(X + int(8 * k), Y + T - int(14 * k), T - int(16 * k), int(11 * k))
            pygame.draw.rect(self.bg, (150, 148, 150), base, border_radius=2)
            pygame.draw.rect(self.bg, (110, 108, 112), base.inflate(0, -base.h // 2).move(0, base.h // 4), 0)
            sw = int(T * 0.42)
            shaft = pygame.Rect(cx - sw // 2, Y + int(T * 0.28), sw, base.top - Y - int(T * 0.28))
            for i in range(sw):                                    # cylindrical shading
                t = i / sw
                v = 0.55 + 0.45 * math.sin(t * math.pi * 0.95 + 0.25)
                col = (int(196 * v), int(192 * v), int(190 * v))
                pygame.draw.line(self.bg, col, (shaft.left + i, shaft.top), (shaft.left + i, shaft.bottom))
            for i in range(1, 6):                                  # fluting
                fxp = shaft.left + int(sw * i / 6)
                pygame.draw.line(self.bg, (120, 118, 120), (fxp, shaft.top + 2), (fxp, shaft.bottom - 2), 1)
            cap = pygame.Rect(X + int(6 * k), Y + int(4 * k), T - int(12 * k), int(T * 0.26))
            pygame.draw.rect(self.bg, (176, 172, 170), cap, border_radius=int(3 * k))
            pygame.draw.rect(self.bg, (214, 210, 206), cap.inflate(-int(6 * k), -int(6 * k)), border_radius=int(2 * k))
            pygame.draw.line(self.bg, (130, 126, 126), (cap.left, cap.bottom - 1), (cap.right - 1, cap.bottom - 1), max(1, int(2 * k)))

    def _draw_statues(self, rng):
        T, k = self.T, self.k
        kinds = ["bust", "vase", "orb", "bust"]
        for i, (x, y) in enumerate(self.m.statues):
            X, Y = x * T, y * T
            cx = X + T // 2
            sh = pygame.Surface((T, T // 2), pygame.SRCALPHA)
            pygame.draw.ellipse(sh, (0, 0, 0, 130), sh.get_rect())
            self.bg.blit(sh, (X + int(4 * k), Y + T - T // 3))
            pl = pygame.Rect(X + int(10 * k), Y + int(T * 0.42), T - int(20 * k), int(T * 0.5))
            pygame.draw.rect(self.bg, (120, 122, 136), pl, border_radius=int(3 * k))
            top = pygame.Rect(pl.left, pl.top, pl.w, int(pl.h * 0.42))
            pygame.draw.rect(self.bg, (196, 198, 210), top, border_radius=int(3 * k))
            pygame.draw.rect(self.bg, (90, 92, 106), pl, 1, border_radius=int(3 * k))
            S = 4
            art = pygame.Surface((T * S, T * S), pygame.SRCALPHA)
            c = T * S // 2
            kind = kinds[i % len(kinds)]
            stone = (226, 224, 218)
            if kind == "bust":
                pygame.draw.ellipse(art, (180, 178, 172), (c - 15 * k * S, c + 2 * k * S, 30 * k * S, 14 * k * S))
                pygame.draw.ellipse(art, stone, (c - 14 * k * S, c, 28 * k * S, 12 * k * S))
                pygame.draw.rect(art, (200, 198, 192), (c - 4 * k * S, c - 8 * k * S, 8 * k * S, 10 * k * S))
                pygame.draw.circle(art, (190, 188, 182), (c + 1 * k * S, c - 15 * k * S), 9 * k * S)
                pygame.draw.circle(art, stone, (c - 1 * k * S, c - 16 * k * S), 8 * k * S)
                pygame.draw.circle(art, (250, 250, 246), (c - 4 * k * S, c - 19 * k * S), 3 * k * S)
            elif kind == "vase":
                pygame.draw.ellipse(art, (150, 70, 36), (c - 11 * k * S, c - 16 * k * S, 22 * k * S, 26 * k * S))
                pygame.draw.rect(art, (150, 70, 36), (c - 5 * k * S, c - 24 * k * S, 10 * k * S, 10 * k * S))
                pygame.draw.ellipse(art, (190, 96, 50), (c - 8 * k * S, c - 26 * k * S, 16 * k * S, 5 * k * S))
                pygame.draw.ellipse(art, (20, 14, 12), (c - 10 * k * S, c - 7 * k * S, 20 * k * S, 6 * k * S))
                pygame.draw.ellipse(art, (220, 140, 90), (c - 6 * k * S, c - 13 * k * S, 5 * k * S, 9 * k * S))
            else:
                pygame.draw.circle(art, (120, 130, 160), (c, c - 10 * k * S), 12 * k * S)
                pygame.draw.circle(art, (170, 186, 220), (c - 3 * k * S, c - 13 * k * S), 8 * k * S)
                pygame.draw.circle(art, (240, 246, 255), (c - 6 * k * S, c - 16 * k * S), 3 * k * S)
            art = pygame.transform.smoothscale(art, (T, T))
            self.bg.blit(art, (X, Y))
            self._add_light(fx.radial_light(int(T * 0.75), (210, 220, 255), peak=0.45, power=1.5, add=0.3), cx, Y + T * 0.35)

    def _draw_search_base(self):
        for pos in self.m.turrets:
            self._draw_one_base(pos)

    def _draw_laser_rails(self):
        """Each laser row gets a steel floor channel and an emitter post at both
        ends, so you can see the trap even when the beam is off."""
        T, k = self.T, self.k
        for g, tiles in self.m.laser_tiles.items():
            xs = sorted(tiles)
            horiz = len({y for _, y in xs}) == 1
            for (x, y) in xs:
                r = pygame.Rect(x * T, y * T, T, T)
                if horiz:
                    ch = pygame.Rect(r.x, r.centery - int(3 * k), T, int(6 * k))
                else:
                    ch = pygame.Rect(r.centerx - int(3 * k), r.y, int(6 * k), T)
                pygame.draw.rect(self.bg, (16, 18, 26), ch)
                pygame.draw.rect(self.bg, (70, 76, 96), ch, max(1, int(1 * k)))
            a, b = xs[0], xs[-1]
            ends = ([(a[0] - 0.5, a[1]), (b[0] + 0.5, b[1])] if horiz else [(a[0], a[1] - 0.5), (b[0], b[1] + 0.5)])
            for ex, ey in ends:
                cx, cy = int((ex + 0.5) * T), int((ey + 0.5) * T)
                body = pygame.Rect(0, 0, int(T * 0.34), int(T * 0.34))
                body.center = (cx, cy)
                pygame.draw.rect(self.bg, (34, 36, 46), body, border_radius=int(5 * k))
                pygame.draw.rect(self.bg, (150, 40, 60), body, max(1, int(2 * k)), border_radius=int(5 * k))
                pygame.draw.circle(self.bg, (255, 70, 90), (cx, cy), max(2, int(4 * k)))
                self.glow.blit(fx.radial_light(int(T * 0.3), (255, 60, 80), peak=0.6, power=1.6, add=0.4),
                               (cx - int(T * 0.3), cy - int(T * 0.3)))

    def _draw_one_base(self, pos):
        T, k = self.T, self.k
        x, y = pos
        cx, cy = x * T + T // 2, y * T + T // 2
        sh = pygame.Surface((T, T // 2), pygame.SRCALPHA)
        pygame.draw.ellipse(sh, (0, 0, 0, 140), sh.get_rect())
        self.bg.blit(sh, (x * T + int(4 * k), y * T + T // 2))
        pts = [(cx + math.cos(a) * T * 0.38, cy + math.sin(a) * T * 0.38) for a in [i * math.pi / 4 + math.pi / 8 for i in range(8)]]
        pygame.draw.polygon(self.bg, (44, 48, 60), pts)
        pygame.draw.polygon(self.bg, (210, 160, 30), pts, max(2, int(3 * k)))
        pygame.draw.circle(self.bg, (30, 32, 42), (cx, cy), int(T * 0.24))

    def _skylight_light(self):
        """Moonlight through the broken skylight: four soft panes on the floor."""
        T = self.T
        x, y = self.m.spawn
        size = int(2.2 * T)
        s = pygame.Surface((size // 3, size // 3), pygame.SRCALPHA)
        kk = size // 3
        pane, gap = kk * 0.2, kk * 0.05
        for i in range(2):
            for j in range(2):
                px, py = kk * 0.28 + i * (pane + gap), kk * 0.3 + j * (pane + gap)
                sk = kk * 0.1
                pygame.draw.polygon(s, (255, 255, 255, 255), [(px + sk, py), (px + pane + sk, py), (px + pane, py + pane), (px, py + pane)])
        s = pygame.transform.smoothscale(pygame.transform.smoothscale(s, (size // 8, size // 8)), (size, size))
        g = fx.radial_light(size // 2, C["moon"], peak=0.9, power=0.7, add=0.6)
        s.blit(g, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self._add_light(s, x * T + T * 0.62, y * T + T * 0.62)
