"""recorder.py: save the game window to .mp4 (ffmpeg) or .gif (Pillow)."""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pygame


class Recorder:
    """mp4 via an ffmpeg pipe if possible, otherwise a GIF via Pillow."""

    def __init__(self, path, size):
        self.path, self.size = path, size
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.proc = None
        self.frames = []
        self.n = 0
        if path.endswith(".mp4"):
            if not shutil.which("ffmpeg"):
                print("ffmpeg not found, recording a GIF instead")
                self.path = path[:-4] + ".gif"
            else:
                w, h = size
                self.proc = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{w}x{h}", "-r", "60", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                     "-crf", "19", "-pix_fmt", "yuv420p", self.path], stdin=subprocess.PIPE)

    def add(self, renderer):
        self.n += 1
        if self.proc:
            self.proc.stdin.write(renderer.frame_rgb())
        elif self.n % 2 == 0:                                  # GIF: 30 fps, half size
            small = pygame.transform.smoothscale(renderer.screen, (self.size[0] // 2, self.size[1] // 2))
            self.frames.append(np.transpose(pygame.surfarray.array3d(small), (1, 0, 2)))

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.frames:
            from PIL import Image
            imgs = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=192) for f in self.frames]
            imgs[0].save(self.path, save_all=True, append_images=imgs[1:], duration=33, loop=0, optimize=False, disposal=1)
        print(f"saved recording -> {self.path}")
