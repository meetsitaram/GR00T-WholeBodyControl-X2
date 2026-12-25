#!/usr/bin/env python3
"""Sim-only: a gantry for damping starts and e-stops in the local sim stack.

The robot hangs in a slight crouch, feet on the floor, from the first moment. When the deploy
reports that it stands and balances, the strap goes slack; when it goes into damping mode
again, the strap catches it where it is and brings it back to that height.
Reads deploy.log and the bridge's robot_pose, drives the bridge's elastic band
through its scene_reset hook. Start the sim with the band on:

  SIMSTACK_SIM_FLAGS="--sim-init-pose gantry-crouch --sim-band-length -0.37 \\
      --sim-band-release-after-s -1 --deploy-extra-arg --start-damped" \\
  SIM_BRIDGE_EXTRA="--strap-gantry"      # pull-only straps, not the rigid band
  python gear_sonic/scripts/simstack_gantry.py --log $SIMSTACK_DIR/logs/deploy.log
"""
import argparse
import json
import math
import subprocess
import sys
import threading
import time

import zmq

sys.path.insert(0, ".")
from gear_sonic.utils.teleop.zmq.robot_pose_zmq import unpack_robot_pose  # noqa: E402
from gear_sonic.utils.teleop.zmq.scene_state_zmq import SCENE_RESET_TOPIC, pack_json  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--log", required=True, help="the stack's deploy.log")
ap.add_argument("--height", type=float, default=0.63, help="pelvis height the strap holds (m); low = feet on the floor, knees bent")
ap.add_argument("--pose-port", type=int, default=5570)
ap.add_argument("--show-port", type=int, default=5561, help="PUB for sim_mirror_viewer --gantry-port")
args = ap.parse_args()

ctx = zmq.Context.instance()
pub = ctx.socket(zmq.PUB)
pub.bind("tcp://127.0.0.1:5560")
pose = ctx.socket(zmq.SUB)
pose.setsockopt_string(zmq.SUBSCRIBE, "robot_pose")
pose.connect(f"tcp://127.0.0.1:{args.pose_port}")


def send(**payload) -> None:
    pub.send(pack_json(SCENE_RESET_TOPIC, payload))


shown = {"tight": True, "x": 0.0, "y": 0.0, "yaw": 0.0}


def show() -> None:
    s = ctx.socket(zmq.PUB)
    s.bind(f"tcp://127.0.0.1:{args.show_port}")
    while True:
        s.send_multipart([b"gantry", json.dumps(shown).encode()])
        time.sleep(0.1)


def pelvis_z() -> float:
    z, end = args.height, time.monotonic() + 0.3
    while time.monotonic() < end:
        if pose.poll(50):
            while pose.poll(0):
                raw = pose.recv()
            px, py, z, qw, qx, qy, qz = (float(v) for v in unpack_robot_pose(raw)["pelvis_qpos_wxyz"][:7])
            shown.update(x=px, y=py, yaw=math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
            break
    return z


def catch() -> None:
    while pose.poll(0):
        pose.recv()
    z = pelvis_z()
    send(band_here=True, band_enable=True, band_length=z - 1.0)
    shown["tight"] = True
    print(f"gantry: caught at pelvis {z:.2f} m, raising to {args.height:.2f} m", flush=True)
    time.sleep(0.1)
    steps = max(1, int(abs(args.height - z) / 0.01))
    for k in range(1, steps + 1):          # about 0.2 m/s
        send(band_length=z + (args.height - z) * k / steps - 1.0)
        time.sleep(0.05)


threading.Thread(target=show, daemon=True).start()
held = True   # the stack starts with the strap tight
print("gantry: holding the robot", flush=True)
tail = subprocess.Popen(["tail", "-n", "+1", "-F", args.log], stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, text=True, errors="replace")
try:
    for line in tail.stdout:
        if "RECOVER complete" in line and held:
            time.sleep(1.5)
            for _ in range(3):
                send(band_enable=False)
                time.sleep(0.1)
            held = False
            shown["tight"] = False
            print("gantry: slack, the robot stands by itself", flush=True)
        elif "-> SAFE_HOLD" in line and not held:
            catch()
            held = True
finally:
    tail.kill()
