"""
fx.py: the juice. Easing curves, particles, floating text, stamps, light textures.

Nothing here knows about RL. Everything here exists to make you go "ooh".
"""
from __future__ import annotations

import math
import os
import random

import numpy as np
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(HERE, "assets", "fonts")


# --------------------------------------------------------------------------
# Easing: t in [0,1] -> [0,1]
# --------------------------------------------------------------------------
def smoothstep(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def ease_out_cubic(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def ease_out_back(t, s=1.9):
    t = max(0.0, min(1.0, t)) - 1
    return t * t * ((s + 1) * t + s) + 1


def ease_in_cubic(t):
    t = max(0.0, min(1.0, t))
    return t ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_color(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def lerp_angle(a, b, t):
    """Interpolate angles the short way round (radians)."""
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


# --------------------------------------------------------------------------
# Fonts
# --------------------------------------------------------------------------
_font_cache: dict = {}


def font(kind: str, size: int) -> pygame.font.Font:
    """kind: 'title' (Anton), 'ui' (Fira Regular), 'ui_med', 'ui_semi', 'ui_bold'."""
    key = (kind, size)
    if key not in _font_cache:
        files = {"title": "Anton-Regular.ttf", "ui": "FiraSans-Regular.ttf",
                 "ui_med": "FiraSans-Medium.ttf", "ui_semi": "FiraSans-SemiBold.ttf",
                 "ui_bold": "FiraSans-Bold.ttf"}
        path = os.path.join(FONT_DIR, files[kind])
        try:
            _font_cache[key] = pygame.font.Font(path, size)
        except (FileNotFoundError, OSError):
            _font_cache[key] = pygame.font.SysFont("arial", size, bold=kind != "ui")
    return _font_cache[key]


_text_cache: dict = {}
_glow_cache: dict = {}


def text(kind, size, s, color, spacing=0) -> pygame.Surface:
    """Render text, optionally letter-spaced (for that small-caps label look).
    Cached: the HUD redraws the same labels 60 times a second."""
    key = (kind, size, s, tuple(color), spacing)
    hit = _text_cache.get(key)
    if hit is not None:
        return hit
    if len(_text_cache) > 3000:
        _text_cache.clear()
    out = _render_text(kind, size, s, color, spacing)
    _text_cache[key] = out
    return out


def _render_text(kind, size, s, color, spacing=0) -> pygame.Surface:
    f = font(kind, size)
    if spacing == 0:
        return f.render(s, True, color)
    glyphs = [f.render(ch, True, color) for ch in s]
    w = sum(g.get_width() for g in glyphs) + spacing * (len(glyphs) - 1)
    out = pygame.Surface((max(1, w), f.get_height()), pygame.SRCALPHA)
    x = 0
    for g in glyphs:
        out.blit(g, (x, 0))
        x += g.get_width() + spacing
    return out


def premultiply(surf: pygame.Surface) -> pygame.Surface:
    """RGB *= alpha. Needed before BLEND_ADD, which ignores alpha (otherwise the
    invisible pixels around text add their colour and you get a solid block)."""
    out = surf.copy()
    rgb = pygame.surfarray.pixels3d(out)
    a = pygame.surfarray.pixels_alpha(out)
    rgb[:] = (rgb.astype(np.uint16) * a[..., None] // 255).astype(np.uint8)
    del rgb, a
    return out


def glow(surf: pygame.Surface, radius: int = 6, strength: int = 2) -> pygame.Surface:
    """A soft blurred copy of surf (cheap blur: shrink, then grow back)."""
    key = (id(surf), surf.get_size(), radius, strength)
    hit = _glow_cache.get(key)
    if hit is not None and hit[0] is surf:
        return hit[1]
    if len(_glow_cache) > 200:
        _glow_cache.clear()
    out = _glow(surf, radius, strength)
    _glow_cache[key] = (surf, out)
    return out


def _glow(surf, radius, strength):
    w, h = surf.get_size()
    pad = radius * 2
    big = pygame.Surface((w + pad * 2, h + pad * 2), pygame.SRCALPHA)
    big.blit(surf, (pad, pad))
    small = pygame.transform.smoothscale(big, (max(1, (w + pad * 2) // radius),
                                              max(1, (h + pad * 2) // radius)))
    out = pygame.transform.smoothscale(small, big.get_size())
    for _ in range(strength - 1):
        out.blit(out, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
    return premultiply(out)          # ready for BLEND_ADD


# --------------------------------------------------------------------------
# Light textures (premultiplied: RGB already scaled by brightness)
# --------------------------------------------------------------------------
def radial_light(radius: int, color, peak: float = 1.0, power: float = 1.6,
                 add: float = 0.5) -> pygame.Surface:
    """A round soft light. Alpha = how much darkness it removes,
    RGB = how much coloured light it adds (BLEND_ADD)."""
    size = radius * 2
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((xs - radius + 0.5) ** 2 + (ys - radius + 0.5) ** 2) / radius
    inten = np.clip(1.0 - d, 0, 1) ** power * peak
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    rgb = pygame.surfarray.pixels3d(surf)
    for i in range(3):
        rgb[..., i] = (color[i] * inten * add).T.clip(0, 255).astype(np.uint8)
    del rgb
    alpha = pygame.surfarray.pixels_alpha(surf)
    alpha[:] = (255 * inten).T.clip(0, 255).astype(np.uint8)
    del alpha
    return surf


def vignette(w: int, h: int, strength: int = 170, color=(0, 0, 0)) -> pygame.Surface:
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xs - w / 2) / (w / 2)
    dy = (ys - h / 2) / (h / 2)
    d = np.clip(np.sqrt(dx * dx + dy * dy) / 1.414, 0, 1)
    a = (np.clip((d - 0.35) / 0.65, 0, 1) ** 1.8) * strength
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    surf.fill(color)
    alpha = pygame.surfarray.pixels_alpha(surf)
    alpha[:] = a.T.astype(np.uint8)
    del alpha
    return surf


def soft_dot(r: int, color) -> pygame.Surface:
    return radial_light(r, color, peak=1.0, power=2.0, add=1.0)


# --------------------------------------------------------------------------
# Particles
# --------------------------------------------------------------------------
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "g", "life", "max_life", "color", "size",
                 "kind", "rot", "vrot", "drag")

    def __init__(self, x, y, vx, vy, life, color, size, kind="spark", g=0.0,
                 drag=0.98):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.life = self.max_life = life
        self.color, self.size, self.kind, self.g, self.drag = color, size, kind, g, drag
        self.rot = random.uniform(0, math.tau)
        self.vrot = random.uniform(-0.3, 0.3)

    def update(self):
        self.vx *= self.drag
        self.vy = self.vy * self.drag + self.g
        self.x += self.vx
        self.y += self.vy
        self.rot += self.vrot
        self.life -= 1
        return self.life > 0


class FloatingText:
    def __init__(self, surf, x, y, life=50, vy=-0.9):
        self.surf, self.x, self.y, self.life, self.max_life, self.vy = surf, x, y, life, life, vy

    def update(self):
        self.y += self.vy
        self.vy *= 0.96
        self.life -= 1
        return self.life > 0

    def draw(self, target):
        t = 1 - self.life / self.max_life
        pop = ease_out_back(min(1, t * 4))
        alpha = 255 if t < 0.6 else int(255 * (1 - (t - 0.6) / 0.4))
        s = self.surf
        if pop < 0.999:
            s = pygame.transform.smoothscale(s, (max(1, int(s.get_width() * pop)),
                                                 max(1, int(s.get_height() * pop))))
        s = s.copy()
        s.set_alpha(alpha)
        target.blit(s, (self.x - s.get_width() / 2, self.y - s.get_height() / 2))


class Stamp:
    """Big slammed-down text: BUSTED / CLEAN GETAWAY / TOO SLOW."""

    def __init__(self, word, sub, color, angle=-7, life=999):
        main = text("title", 80, word, color)
        dark = text("title", 80, word, (6, 8, 18))
        w, h = main.get_size()
        pad = 30
        self.surf = pygame.Surface((w + pad * 2, h + pad * 2), pygame.SRCALPHA)
        for dx in range(-4, 5, 2):                       # chunky dark outline
            for dy in range(-4, 7, 2):
                self.surf.blit(dark, (pad + dx, pad + dy))
        self.surf.blit(main, (pad, pad))
        g = glow(main, radius=10, strength=1)
        self.glow = pygame.transform.rotozoom(g, angle, 1.0)
        self.surf = pygame.transform.rotozoom(self.surf, angle, 1.0)
        self.sub = text("ui_semi", 20, sub, (230, 233, 242), spacing=3) if sub else None
        self.age = 0
        self.life = life

    def update(self):
        self.age += 1
        return self.age < self.life

    def draw(self, target, cx, cy):
        t = self.age / 12
        scale = lerp(1.7, 1.0, ease_out_back(t, 2.0)) if t < 1 else 1.0
        alpha = int(255 * min(1.0, t * 3))
        s = pygame.transform.rotozoom(self.surf, 0, scale) if scale != 1.0 else self.surf.copy()
        s.set_alpha(alpha)
        g = pygame.transform.rotozoom(self.glow, 0, scale)
        k = int(255 * min(1.0, t * 3) * (0.75 + 0.25 * math.sin(self.age * 0.12)))
        g.fill((k, k, k, 255), special_flags=pygame.BLEND_RGBA_MULT)
        target.blit(g, (cx - g.get_width() / 2, cy - g.get_height() / 2), special_flags=pygame.BLEND_ADD)
        target.blit(s, (cx - s.get_width() / 2, cy - s.get_height() / 2))
        if self.sub and self.age > 12:
            a = int(255 * min(1, (self.age - 12) / 12))
            sub = self.sub.copy()
            sub.set_alpha(a)
            target.blit(sub, (cx - sub.get_width() / 2, cy + 62))


class FX:
    """Owns every short-lived effect and draws them in the right layer."""

    def __init__(self):
        self.particles: list[Particle] = []
        self.add_particles: list[Particle] = []      # additive (sparks, motes)
        self.texts: list[FloatingText] = []
        self.stamp: Stamp | None = None
        self.shake = 0.0
        self.flash_color = (0, 0, 0)
        self.flash = 0.0                              # 0..1, decays
        self._dot_cache: dict = {}

    def clear(self):
        self.particles.clear()
        self.add_particles.clear()
        self.texts.clear()
        self.stamp = None
        self.shake = 0.0
        self.flash = 0.0

    # ---- spawners ---------------------------------------------------------
    def burst(self, x, y, n, color, speed=4.0, life=40, size=3, g=0.05, additive=True,
              kind="spark", up_bias=0.0):
        for _ in range(n):
            a = random.uniform(0, math.tau)
            v = random.uniform(0.3, 1.0) * speed
            p = Particle(x, y, math.cos(a) * v, math.sin(a) * v - up_bias,
                         int(life * random.uniform(0.6, 1.2)), color,
                         size * random.uniform(0.6, 1.3), kind=kind, g=g)
            (self.add_particles if additive else self.particles).append(p)

    def confetti(self, x, y, n, colors):
        for _ in range(n):
            a = random.uniform(-math.pi * 0.9, -math.pi * 0.1)
            v = random.uniform(4, 10)
            self.particles.append(Particle(x, y, math.cos(a) * v, math.sin(a) * v,
                                           random.randint(70, 120), random.choice(colors),
                                           random.uniform(4, 8), kind="confetti",
                                           g=0.22, drag=0.985))

    def mote(self, x, y, color):
        self.add_particles.append(Particle(x, y, random.uniform(-0.15, 0.15),
                                           random.uniform(-0.25, 0.05),
                                           random.randint(50, 110), color,
                                           random.uniform(1.2, 2.6), kind="mote", g=0,
                                           drag=1.0))

    def float_text(self, s, x, y, color, size=26, kind="title"):
        self.texts.append(FloatingText(text(kind, size, s, color), x, y))

    # ---- per frame --------------------------------------------------------
    def update(self):
        self.particles = [p for p in self.particles if p.update()]
        self.add_particles = [p for p in self.add_particles if p.update()]
        self.texts = [t for t in self.texts if t.update()]
        if self.stamp:
            self.stamp.update()
        self.shake *= 0.86
        self.flash *= 0.86

    def shake_offset(self):
        if self.shake < 0.3:
            return 0, 0
        return (random.uniform(-1, 1) * self.shake, random.uniform(-1, 1) * self.shake)

    def _dot(self, r, color):
        key = (int(r * 2), color)
        if key not in self._dot_cache:
            self._dot_cache[key] = soft_dot(max(2, int(r * 2)), color)
        return self._dot_cache[key]

    def draw_normal(self, target):
        for p in self.particles:
            alpha = min(1.0, p.life / (p.max_life * 0.3))
            if p.kind == "confetti":
                w, h = p.size, p.size * 0.5 * abs(math.cos(p.rot * 2)) + 1
                s = pygame.Surface((int(w) + 2, int(h) + 2), pygame.SRCALPHA)
                s.fill((*p.color, int(255 * alpha)))
                s = pygame.transform.rotate(s, math.degrees(p.rot))
                target.blit(s, (p.x - s.get_width() / 2, p.y - s.get_height() / 2))
            else:
                pygame.draw.circle(target, p.color, (int(p.x), int(p.y)), max(1, int(p.size)))

    def draw_additive(self, target):
        for p in self.add_particles:
            t = p.life / p.max_life
            if p.kind == "mote":
                k = math.sin(t * math.pi) * 0.55
            else:
                k = t
            dot = self._dot(p.size * (1.0 + (1 - t) * 0.3), p.color)
            if k < 0.98:
                dot = dot.copy()
                dot.fill((int(255 * k),) * 3 + (255,), special_flags=pygame.BLEND_RGBA_MULT)
            target.blit(dot, (p.x - dot.get_width() / 2, p.y - dot.get_height() / 2),
                        special_flags=pygame.BLEND_ADD)

    def draw_texts(self, target):
        for t in self.texts:
            t.draw(target)
