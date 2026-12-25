"""Gamepad picture for the sim window: which buttons the SIM is receiving.

Draws from the pad daemon's own ``pad_state`` messages (pc2_pad_daemon.py
--pub-port), the same ones pad_locomotion_bridge drives from, so a button that
lights up here is a button the sim got. Read-only. Xbox layout.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 640, 250
BG, LINE, OFF, INK = (24, 26, 30), (92, 98, 108), (52, 56, 64), (236, 238, 242)
ON, WARN, DIM = (255, 176, 32), (240, 84, 72), (150, 156, 166)
A, B, X, Y, LB, RB, VIEW, MENU, GUIDE, LS, RS = range(11)
HOLD_S, WINDOW_S = 3.0, 8.0  # launch gesture, as in pc2_pad_daemon.py
STALE_S = 0.6                # the daemon repeats the state at 5 Hz


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


class PadHud:
    def __init__(self, ctx, host: str, port: int, status_file: str = ""):
        import zmq
        self._zmq = zmq
        self.sub = ctx.socket(zmq.SUB)
        self.sub.setsockopt_string(zmq.SUBSCRIBE, "pad_state")
        self.sub.connect(f"tcp://{host}:{port}")
        self.status_file = status_file
        self.status, self._status_t = "", 0.0
        self.starting_s = None  # seconds since the status file said "sim start"
        self.axes, self.btns, self.hats = [], [], []
        self.t_pad = -1e9
        self.hold_t0, self.armed_until, self.fired_t = None, 0.0, -1e9
        self.f_big, self.f_mid, self.f_small = _font(19), _font(15), _font(12)
        self._key, self._img = None, None

    # -- input ---------------------------------------------------------------
    def poll(self) -> None:
        while True:
            try:
                msg = self.sub.recv_multipart(self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
            try:
                d = json.loads(msg[-1])
                self.axes, self.btns, self.hats = d["axes"], d["buttons"], d.get("hats") or []
                self.t_pad = time.monotonic()
                self._gesture(self.t_pad)
            except (ValueError, KeyError, TypeError):
                continue
        now = time.monotonic()
        if self.status_file and now - self._status_t > 0.3:
            self._status_t = now
            self.starting_s = None
            try:
                age = time.time() - os.path.getmtime(self.status_file)
                with open(self.status_file) as f:
                    last = (f.read().strip().splitlines() or [""])[-1]
                self.status = last if age < 12.0 else ""
                if last.endswith("sim start") and age < 90.0:
                    self.starting_s = age
            except OSError:
                self.status = ""

    def _btn(self, i: int) -> bool:
        return i < len(self.btns) and bool(self.btns[i])

    def _axis(self, i: int, rest: float = 0.0) -> float:
        return float(self.axes[i]) if i < len(self.axes) else rest

    def _gesture(self, now: float) -> None:
        """Follow the daemon's hold-3-s-then-Y gesture, for display only."""
        four = self._btn(LB) and self._btn(RB) and self._axis(2, -1) > 0.5 and self._axis(5, -1) > 0.5
        if now < self.armed_until:
            if self._btn(Y):
                self.armed_until, self.fired_t = 0.0, now
            elif self._btn(A) or self._btn(B) or self._btn(X):
                self.armed_until = 0.0
        elif four:
            if self.hold_t0 is None:
                self.hold_t0 = now
            elif now - self.hold_t0 >= HOLD_S:
                self.armed_until, self.hold_t0 = now + WINDOW_S, None
        else:
            self.hold_t0 = None

    # -- drawing -------------------------------------------------------------
    def image(self, sim_state: str) -> tuple[np.ndarray, bool]:
        """(H x W x 3 uint8 top row first, changed since the last call)."""
        now = time.monotonic()
        live = now - self.t_pad < STALE_S
        if "REFUSED" in self.status:
            note, col = self.status[self.status.index("REFUSED"):], WARN
        elif not live:
            note, col = "NO GAMEPAD REACHING THE SIM", WARN
        elif now < self.armed_until:
            note, col = f"ARMED: press Y  ({self.armed_until - now:.0f} s)", ON
        elif self.hold_t0 is not None:
            note, col = f"launch gesture {now - self.hold_t0:.1f} / {HOLD_S:.0f} s", ON
        elif now - self.fired_t < 4.0:
            note, col = "Y pressed: launching", ON
        else:
            note, col = "gamepad live", DIM
        if self.starting_s is not None and sim_state == "NOT RUNNING":
            sim_state = f"STARTING, please wait ({self.starting_s:.0f} of about 10 s)"
            note = "" if live else note
        key = (sim_state, note, live, tuple(round(a, 2) for a in self.axes), tuple(self.btns), str(self.hats))
        if key == self._key:
            return self._img, False
        self._key = key

        im = Image.new("RGB", (WIDTH, HEIGHT), BG)
        d = ImageDraw.Draw(im)
        d.text((14, 9), f"SIM: {sim_state}", font=self.f_big, fill=INK)
        d.text((WIDTH - 14, 12), note, font=self.f_mid, fill=col, anchor="ra")
        d.line((0, 40, WIDTH, 40), fill=LINE)

        def on(i):
            return live and self._btn(i)

        def label(xy, text, lit, font=None):
            d.text(xy, text, font=font or self.f_mid, fill=BG if lit else INK, anchor="mm")

        # triggers (fill with travel) and bumpers
        for x, ax, bt, t, b in ((40, 2, LB, "L2", "L1"), (460, 5, RB, "R2", "R1")):
            v = max(0.0, min(1.0, (self._axis(ax, -1) + 1) / 2)) if live else 0.0
            d.rounded_rectangle((x, 52, x + 140, 74), 6, fill=OFF, outline=LINE)
            if v > 0.03:
                d.rounded_rectangle((x, 52, x + max(12, int(140 * v)), 74), 6, fill=ON)
            label((x + 70, 63), t, v > 0.55)
            d.rounded_rectangle((x, 80, x + 140, 102), 6, fill=ON if on(bt) else OFF, outline=LINE)
            label((x + 70, 91), b, on(bt))
        # sticks
        for cx, cy, ax, bt, name in ((90, 170, 0, LS, "walk"), (400, 190, 3, RS, "turn")):
            sx, sy = (self._axis(ax), self._axis(ax + 1)) if live else (0.0, 0.0)
            moved = max(abs(sx), abs(sy)) > 0.12
            d.ellipse((cx - 42, cy - 42, cx + 42, cy + 42), fill=OFF, outline=ON if moved else LINE, width=2)
            px, py = cx + int(24 * sx), cy + int(24 * sy)
            d.ellipse((px - 17, py - 17, px + 17, py + 17), fill=ON if moved or on(bt) else LINE)
            d.text((cx, cy + 52), name, font=self.f_small, fill=DIM, anchor="mm")
        # D-pad
        hx, hy = (self.hats[0] if live and self.hats else (0, 0))
        cx, cy = 230, 190
        d.rectangle((cx - 12, cy - 12, cx + 12, cy + 12), fill=OFF)
        for dx, dy, lit in ((0, -1, hy > 0), (0, 1, hy < 0), (-1, 0, hx < 0), (1, 0, hx > 0)):
            x, y = cx + 25 * dx, cy + 25 * dy
            d.rounded_rectangle((x - 12, y - 12, x + 12, y + 12), 4, fill=ON if lit else OFF, outline=LINE)
        d.text((cx, cy + 50), "D-pad", font=self.f_small, fill=DIM, anchor="mm")
        # view / menu
        for x, i, t in ((280, VIEW, "View"), (340, MENU, "Menu")):
            d.rounded_rectangle((x - 25, 114, x + 25, 134), 8, fill=ON if on(i) else OFF, outline=LINE)
            label((x, 124), t, on(i), self.f_small)
        # face buttons
        for dx, dy, i, t in ((0, 1, A, "A"), (1, 0, B, "B"), (-1, 0, X, "X"), (0, -1, Y, "Y")):
            x, y = 540 + 38 * dx, 176 + 38 * dy
            d.ellipse((x - 19, y - 19, x + 19, y + 19), fill=ON if on(i) else OFF, outline=LINE, width=2)
            label((x, y), t, on(i))
        self._img = np.asarray(im)
        return self._img, True


def sim_state_text(f: dict | None, stale_s: float) -> str:
    """Plain words for the controller state in the latest x2_debug fields."""
    if f is None or stale_s > 1.5:
        return "NOT RUNNING"

    def flag(k):
        return k in f and bool(np.asarray(f[k]).ravel()[0])
    if flag("in_recover"):
        return "STANDING UP"
    if flag("tilt_trip"):
        return "DAMPING MODE"
    return "SONIC IN CONTROL"
