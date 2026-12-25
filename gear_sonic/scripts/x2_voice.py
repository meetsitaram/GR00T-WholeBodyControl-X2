#!/usr/bin/env python3
"""x2_voice: the robot says what just happened, through its own head speaker.

Ported 2026-12-24 from x2-perception (deploy/acp/robot/x2p_voice.py, robot-tested
2026-12-08) for the SONIC gamepad ritual. LISTENS ONLY: it commands nothing, and
nothing in the ritual, the planner or the deploy waits for it.

Sources:
  * UDP 127.0.0.1:5695, JSON {"text": ..., "prio": 0..10} -- notes from
    pad_locomotion_bridge.py (same wire as x2-perception's pad.py)
  * ritual_fired.log  -- ritual_start_sonic.sh (start, gate, refused, live)
  * deploy_pane.log   -- the x2_deploy tmux pane (MC handoff, SAFE_HOLD, RECOVER)

Backends:  tts    the robot's own voice: aimdk PlayTts (PC3 owns the speaker)
           print  print only (desktop tests, log replays)

    x2_voice.py --backend tts --log-dir /home/run/gear-sonic/log --hello "Voice on."
    x2_voice.py --replay DIR       # print what a recorded log folder would say
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

PORT = 5695
SAFETY, WARN, INFO = 10, 8, 6

# (regex on one log line, text, priority); first match wins; None text = ignore.
RITUAL = [
    (r"RITUAL START", "Starting. Hold me.", INFO),
    (r"RE-START REFUSED: no answer", "No answer from the controller.", WARN),
    (r"x2_deploy: still starting", "Still starting. Wait.", WARN),
    (r"GATE FAILED", "Start refused. No motion stream from the planner.", WARN),
    (r"GATE PASSED", "Checks passed.", INFO),
    (r"x2_deploy: already running", "Already running, and not in damping mode.", WARN),
    (r"DEPLOY REFUSED", "Start refused. Check the log.", WARN),
    (r"DEPLOY TIMEOUT", "No answer from the controller. Check the log.", WARN),
    (r"pc2_kplanner: EXITED", "Warning. The planner stopped.", SAFETY),
    (r"pad_bridge: EXITED", "Warning. The gamepad bridge stopped.", SAFETY),
    (r"x2_pose_watchdog: EXITED", "Warning. The pose watchdog stopped.", SAFETY),
]
DEPLOY = [
    # RECOVER / SAFE_HOLD lines first: "RECOVER aborted ... -> SAFE_HOLD" must not read as a fresh trip.
    (r"RECOVER aborted", "Stand up stopped. Going into damping mode. Hold me.", SAFETY),
    (r"RECOVER complete", "Standing. Control engaged.", WARN),
    (r"SAFE_HOLD -> RECOVER \(attempt", "Standing up. Keep holding me.", WARN),
    (r"RECOVER blocked \(recovery attempts", "No stand up attempts left. Restart needed.", WARN),
    (r"RECOVER blocked", None, 0),                      # the pad bridge says how to clear
    (r"robot reads upright", "Upright. Hold me still.", WARN),
    (r"operator E-STOP on pose wire", "Damping mode. Hold me.", SAFETY),
    (r"\[mc-em\].*stop-app mc also failed|/json/stop_app failed", "Start refused. The robot controller did not stop.", WARN),
    (r"START IGNORED: not in damping mode", "Already standing. Start ignored.", WARN),
    (r"START IGNORED: robot state", "No sensor data. I stay in damping mode.", SAFETY),
    (r"START IGNORED: the e-stop", "Release the emergency stop first.", SAFETY),
    (r"DAMPING START REFUSED", "Start refused. The robot controller did not stop.", SAFETY),
    (r"DAMPING START: SONIC has the robot", "Damping mode.", SAFETY),
    (r"ANOTHER CONTROLLER is commanding", "Warning. Another controller is running.", SAFETY),
    (r"\[handoff\].*stopping MC", "Taking over now. Hold me.", WARN),
    (r"bus check WARNING", "Warning. The robot controller may still be running.", SAFETY),
    (r"start-trigger sentinel touched", "Robot controller handed over.", WARN),
    (r"Autostart elapsed.*-> CONTROL", "Control engaged.", WARN),
    (r"SAFE_IDLE -> CONTROL", "Motion stream back.", INFO),
    (r"CONTROL -> SAFE_IDLE", "Motion stream lost. Holding still.", WARN),
    (r"state stale 3 consecutive", "Sensors lost. Going into damping mode. Hold me.", SAFETY),
    (r"operator E-STOP \(wire flag\)", None, 0),        # said above
    (r"-> SAFE_HOLD\s*$", "Safety stop. Hold me.", SAFETY),
    (r"cmd exited with status=0", "Control stopped.", WARN),
    (r"cmd exited with status=", "Control stopped with an error.", WARN),
]
LOGS = (("ritual_fired.log", RITUAL), ("deploy_pane.log", DEPLOY))
# the same text again within this many seconds is dropped
REPEAT_S = {"Upright. Hold me still.": 6.0, "Damping mode. Hold me.": 6.0}
REPEAT_DEFAULT_S = 2.0
SAY_S_PER_WORD, SAY_GAP_S = 0.45, 0.7     # robot TTS pace + pause between notes
MIN_SAY_S = 1.2                            # a note is heard at least this long before the next one cuts in
STALE_S = 8.0                              # an info note still queued after this long is dropped; warnings are kept
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class Speaker:
    def __init__(self, backend: str) -> None:
        self.backend, self.last = backend, {}
        self.q: list = []
        self.cv = threading.Condition()
        if backend == "tts":
            import rclpy
            from aimdk_msgs.srv import PlayTts
            rclpy.init()
            self.PlayTts = PlayTts
            self.node = rclpy.create_node("x2_voice")
            self.cli = self.node.create_client(PlayTts, "/aimdk_5Fmsgs/srv/PlayTts")
            threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str, prio: int = INFO) -> None:
        now = time.monotonic()
        if now - self.last.get(text, -1e9) < REPEAT_S.get(text, REPEAT_DEFAULT_S):
            return
        self.last[text] = now
        print(f"{time.strftime('%H:%M:%S')} say [{prio}] {text}", flush=True)
        with self.cv:
            # Late notes mislead: only the newest one waits (2026-12-25: "I am limp" was said while the
            # robot already stood). An ordinary note does not push out a waiting safety note.
            self.q[:] = [x for x in self.q if x[1] >= SAFETY > prio]
            self.q.append((text, prio, now))
            self.cv.notify()

    def _run(self) -> None:
        while True:
            with self.cv:
                while not self.q:
                    self.cv.wait()
                text, prio, t_in = self.q.pop(0)
            if prio < WARN and time.monotonic() - t_in > STALE_S:
                print(f"  dropped (stale): {text}", flush=True)
                continue
            try:
                self._play(text, prio)
            except Exception as e:              # noqa: BLE001 -- a speaker fault must never end the process
                print(f"speak failed: {e!r}", flush=True)

    def _play(self, text: str, prio: int) -> None:
        if self.backend == "pc":
            p = subprocess.Popen(["spd-say", "--wait", "--", text])
            t0 = time.monotonic()
            while p.poll() is None and time.monotonic() < t0 + 10.0:
                if self._newer(t0, prio):
                    subprocess.run(["spd-say", "--cancel"], check=False)
                    return
                time.sleep(0.05)
            return
        if self.backend != "tts":
            return
        r = self.PlayTts.Request()
        r.header.header.stamp = self.node.get_clock().now().to_msg()
        r.tts_req.text = text
        # 2026-12-08 robot test: notes below priority 7, or not interrupting, were accepted but never heard.
        r.tts_req.priority_level.value = max(prio, 7)
        r.tts_req.domain = "x2_sonic"
        r.tts_req.trace_id = f"x2_{int(time.time() * 1000)}"
        r.tts_req.is_interrupted = True
        if not self.cli.wait_for_service(timeout_sec=5.0):
            print(f"  TTS service not found: {text}", flush=True)
            return

        def done(f, t=text):
            try:
                ok = f.result().tts_resp.is_success
                print(f"{time.strftime('%H:%M:%S')}  tts {'ok' if ok else 'FAILED'}: {t}", flush=True)
            except Exception as e:              # noqa: BLE001
                print(f"  tts FAILED: {t} ({e!r})", flush=True)

        self.cli.call_async(r).add_done_callback(done)
        # a new note interrupts this one on the robot, so wait until it is said or has been overtaken
        t0 = time.monotonic()
        while time.monotonic() < t0 + SAY_S_PER_WORD * len(text.split()) + SAY_GAP_S:
            if self._newer(t0, prio):
                return
            time.sleep(0.05)

    def _newer(self, t0: float, prio: int) -> bool:
        """A waiting note takes over: a safety note over an ordinary one at once, else once the
        current one had MIN_SAY_S to be understood. Ordinary notes let a safety note finish."""
        with self.cv:
            if not self.q:
                return False
            new = self.q[0][1]
        if new >= SAFETY > prio:
            return True
        return (new >= SAFETY or prio < SAFETY) and time.monotonic() - t0 > MIN_SAY_S


def match(rules, line: str):
    for rx, text, prio in rules:
        if re.search(rx, line):
            return text, prio
    return None, 0


class Tail:
    """Follows a log from its current end; survives truncation and late creation."""

    def __init__(self, path: str, rules, from_start: bool = False) -> None:
        self.path, self.rules, self.buf = path, rules, b""
        self.pos = 0 if from_start or not os.path.exists(path) else os.path.getsize(path)

    def poll(self, say) -> None:
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size < self.pos:                     # truncated or replaced: read the new file from its start
            self.pos, self.buf = 0, b""
        if size == self.pos:
            return
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read(size - self.pos)
        self.pos += len(data)
        *lines, self.buf = (self.buf + data).split(b"\n")
        for raw in lines:
            line = ANSI.sub("", raw.decode("utf-8", "replace")).rstrip("\r")
            text, prio = match(self.rules, line)
            if text:
                say(text, prio)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("tts", "pc", "print"), default="tts",
                    help="tts = the robot's head speaker, pc = this computer (spd-say), print = log only")
    ap.add_argument("--log-dir", default=os.path.join(os.environ.get("PC2_PREFIX", "/home/run/gear-sonic"), "log"))
    ap.add_argument("--hello", default="", help="said once at start")
    ap.add_argument("--replay", help="print the notes for a recorded log folder, then exit")
    a = ap.parse_args()
    if a.replay:
        for name, rules in LOGS:
            p = os.path.join(a.replay, name)
            if os.path.exists(p):
                print(f"== {name}", flush=True)
                Tail(p, rules, from_start=True).poll(lambda t, pr: print(f"   {t} [{pr}]"))
        return 0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("127.0.0.1", PORT))
    except OSError:                             # never two voices
        print(f"x2_voice: UDP {PORT} is taken, another voice is running -- exiting", flush=True)
        return 1
    sock.settimeout(0.1)
    tails = [Tail(os.path.join(a.log_dir, n), r) for n, r in LOGS]
    sp = Speaker(a.backend)
    print(f"x2_voice: backend {a.backend}, UDP 127.0.0.1:{PORT}, logs in {a.log_dir}", flush=True)
    if a.hello:
        sp.say(a.hello)
    while True:
        try:
            msg = json.loads(sock.recv(2048).decode())
            if msg.get("text"):
                sp.say(str(msg["text"])[:200], int(msg.get("prio", INFO)))
        except (ValueError, OSError, TypeError, AttributeError):   # timeout is an OSError
            pass
        for t in tails:
            t.poll(sp.say)


if __name__ == "__main__":
    sys.exit(main())
