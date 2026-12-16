# /// script
# dependencies = [
#   "numpy",
# ]
# ///
"""
Browser entry point (pygbag). The GitHub Action copies this file plus the game
into one folder and compiles it to WebAssembly. You never run this yourself.

pygbag rules followed here:
  - numpy is imported first, at the top of main.py
  - the game loop is async and yields every frame (Play.run_async)
"""
import numpy  # noqa: F401  (must come first for pygbag)
import asyncio

import pygame  # noqa: F401

from play import Play, parse


async def main():
    game = Play(parse(["--web"]))
    await game.run_async()


asyncio.run(main())
