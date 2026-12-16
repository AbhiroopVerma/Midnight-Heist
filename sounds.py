"""
sounds.py: every sound in the game is synthesised here with numpy (no audio files).
If there's no audio device, everything quietly becomes a no-op.
"""
from __future__ import annotations

import numpy as np

RATE = 44100


def _env(n, attack=0.005, release=0.2):
    t = np.arange(n) / RATE
    a = np.clip(t / max(attack, 1e-4), 0, 1)
    r = np.exp(-t / max(release, 1e-4))
    return a * r


def _tone(freq, dur, wave="sine", attack=0.005, release=0.2, vol=0.5):
    n = int(RATE * dur)
    t = np.arange(n) / RATE
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(freq, n)) / RATE if np.ndim(freq) else 2 * np.pi * freq * t
    if wave == "sine":
        x = np.sin(ph)
    elif wave == "square":
        x = np.sign(np.sin(ph)) * 0.6
    elif wave == "saw":
        x = 2 * ((ph / (2 * np.pi)) % 1) - 1
    else:
        x = np.random.default_rng(0).uniform(-1, 1, n)
    return x * _env(n, attack, release) * vol


def _mix(*parts):
    n = max(len(p) for p in parts)
    out = np.zeros(n)
    for p in parts:
        out[:len(p)] += p
    return out


def _seq(notes, gap, **kw):
    """Notes one after another, each starting `gap` seconds after the last."""
    parts = []
    for i, (f, d) in enumerate(notes):
        pad = np.zeros(int(RATE * gap * i))
        parts.append(np.concatenate([pad, _tone(f, d, **kw)]))
    return _mix(*parts)


def build() -> dict:
    s = {}
    # soft footstep: a short filtered noise tick
    noise = np.random.default_rng(1).uniform(-1, 1, int(RATE * 0.05))
    tick = np.convolve(noise, np.ones(12) / 12, mode="same") * _env(len(noise), 0.001, 0.012) * 0.35
    s["step"] = tick
    s["bump"] = _tone(90, 0.12, "sine", 0.002, 0.05, 0.5)
    # gold: bright two-note coin chime
    s["gold"] = _seq([(988, 0.25), (1319, 0.5)], 0.08, wave="sine", release=0.18, vol=0.4)
    # jewel: sparkly arpeggio
    s["jewel"] = _seq([(1568, 0.2), (2093, 0.2), (2637, 0.35)], 0.05, wave="sine", release=0.1, vol=0.28)
    # busted: falling siren + thud
    n = int(RATE * 0.9)
    sweep = np.linspace(880, 440, n) + 60 * np.sin(np.arange(n) / RATE * 2 * np.pi * 6)
    s["busted"] = _mix(_tone(sweep, 0.9, "square", 0.005, 0.5, 0.22), _tone(70, 0.3, "sine", 0.002, 0.12, 0.7))
    # escape: rising fanfare
    s["escape"] = _seq([(523, 0.25), (659, 0.25), (784, 0.25), (1047, 0.6)], 0.11, wave="saw", release=0.2, vol=0.18)
    # laser arming: short zap
    s["laser"] = _tone(np.linspace(1800, 600, int(RATE * 0.12)), 0.12, "square", 0.001, 0.05, 0.12)
    # match result
    s["win"] = _seq([(523, 0.3), (659, 0.3), (784, 0.3), (1047, 0.3), (1319, 0.9)], 0.13, wave="saw", release=0.3, vol=0.18)
    s["lose"] = _seq([(392, 0.4), (370, 0.4), (349, 0.4), (330, 1.0)], 0.3, wave="square", release=0.35, vol=0.3)
    s["turn"] = _tone(660, 0.05, "sine", 0.002, 0.03, 0.18)
    return s


class Sfx:
    def __init__(self, enabled=True, log=False):
        self.ok = False
        self.sounds = {}
        self.events = [] if log else None     # (frame, name, volume): to give a recording a soundtrack
        self.frame = 0
        if not enabled:
            return
        try:
            import pygame
            pygame.mixer.pre_init(RATE, -16, 2, 512)
            pygame.mixer.init()
            for k, w in build().items():
                a = (np.clip(w, -1, 1) * 32767 * 0.8).astype(np.int16)
                self.sounds[k] = pygame.sndarray.make_sound(np.ascontiguousarray(np.column_stack([a, a])))
            self.ok = True
        except Exception:             # no audio device: play silently
            self.ok = False

    def play(self, name, vol=1.0):
        if self.events is not None:
            self.events.append((self.frame, name, vol))
        if self.ok and name in self.sounds:
            snd = self.sounds[name]
            snd.set_volume(vol)
            snd.play()


def soundtrack(events, fps, n_frames, path):
    """Mix logged sound events into a 16-bit WAV, sample-accurate to the video frames."""
    import wave
    lib = build()
    out = np.zeros(int(n_frames / fps * RATE) + RATE)
    for frame, name, vol in events:
        if name not in lib:
            continue
        i = int(frame / fps * RATE)
        w = lib[name] * vol
        out[i:i + len(w)] += w[:max(0, len(out) - i)]
    peak = max(1.0, float(np.abs(out).max()))
    a = (out / peak * 32767 * 0.9).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(a.tobytes())
    return path
