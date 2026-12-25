#!/usr/bin/env python3
"""Host-side mirror viewer for the docker sim stack — stall-proof by design.

WHY THIS EXISTS (2026-08-29): running the MuJoCo viewer INSIDE the x2sim
container (`--sim-viewer`) needs NV-GLX on the forwarded display, which the
container's X client doesn't get; worse, the failed/stalled GL init blocked
the bridge's physics thread >500 ms and the deploy's staleness guard
E-STOPPED the run mid-rehearsal. This viewer instead renders on the HOST
GPU from the sim's existing read-only telemetry, so it can never touch the
control loop:

    robot_pose :5570  (bridge PUB)  -> pelvis qpos[0:7]  [x y z qw qx qy qz]
    x2_debug   :5659  (deploy PUB)  -> body_q (31, MJ order)

Full qpos = 7 + 31 = 38; we set it and mj_forward — pure kinematic mirror.

    python gear_sonic/scripts/sim_mirror_viewer.py            # sim defaults
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

MJCF_DEFAULT = str(REPO / "gear_sonic/data/assets/robot_description/mjcf/x2_ultra.xml")


def idle_qpos(model, body_qadr, body_names, pose_name: str):
    """qpos of a sim_init_poses.yaml pose: what the sim will start in. Without
    it the window shows the MJCF zero pose (dead-straight legs) until telemetry."""
    import yaml
    from gear_sonic.scripts.eval_x2_mujoco import DEFAULT_DOF, MUJOCO_JOINT_NAMES
    poses = yaml.safe_load((REPO / "gear_sonic_deploy/configs/sim_init_poses.yaml").read_text())
    entry = poses.get("poses", poses)[pose_name]
    offsets = entry.get("offsets_rad") or {}
    want = {n: float(q) + float(offsets.get(n, 0.0)) for n, q in zip(MUJOCO_JOINT_NAMES, DEFAULT_DOF)}
    q = model.qpos0.copy()
    q[0:7] = [0.0, 0.0, float(entry["pelvis_z"]), 1.0, 0.0, 0.0, 0.0]
    q[body_qadr] = [want[n] for n in body_names]
    return q


def draw_gantry(scn, torso_pos, torso_mat, pelvis_quat, info: dict) -> None:
    """Gantry frame and shoulder straps (same geometry as the bridge's
    StrapGantry). Tight: fixed where it holds the robot. Slack: rolled along."""
    import mujoco
    tight = info["tight"]
    if tight:
        x, y, yaw = info["x"], info["y"], info["yaw"]
    else:
        w, i, j, k = pelvis_quat
        x, y, yaw = torso_pos[0], torso_pos[1], float(np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k)))
    side, fwd = np.array([-np.sin(yaw), np.cos(yaw), 0.0]), np.array([np.cos(yaw), np.sin(yaw), 0.0])
    top = np.array([x, y, 2.1])
    steel, strap = (0.55, 0.58, 0.62, 1.0), ((1.0, 0.62, 0.1, 1.0) if tight else (0.6, 0.6, 0.6, 1.0))
    lines = [(top - 0.7 * side, top + 0.7 * side, 0.025, steel)]
    for s in (-1.0, 1.0):
        post = top + 0.7 * s * side
        foot = post * np.array([1, 1, 0]) + np.array([0, 0, 0.03])
        lines += [(foot, post, 0.025, steel), (foot - 0.45 * fwd, foot + 0.45 * fwd, 0.025, steel)]
        bar = top + 0.2 * s * side
        p = torso_pos + torso_mat @ np.array([0.014, 0.12 * s, 0.24])
        if tight:
            lines.append((bar, p, 0.010, strap))
        else:                                    # loose loop
            mid = (bar + p) / 2 + 0.10 * s * side - np.array([0, 0, 0.12])
            lines += [(bar, mid, 0.010, strap), (mid, p, 0.010, strap)]
    scn.ngeom = 0
    for a, b, r, rgba in lines:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.array(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, a, b)
        scn.ngeom += 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mjcf", default=MJCF_DEFAULT)
    ap.add_argument("--pose-port", type=int, default=5570,
                    help="bridge robot_pose PUB (ground-truth pelvis qpos)")
    ap.add_argument("--debug-port", type=int, default=5659,
                    help="deploy x2_debug PUB (sim stack 5659)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--with-omnihand", action="store_true",
                    help="render the composed X2 + OmniHand model (what the bridge simulates "
                         "under --with-omnihand) with fingers mirrored from the kplanner pose wire")
    ap.add_argument("--hand-pose-port", type=int, default=5656,
                    help="kplanner pose PUB carrying left/right_hand_joints[10] (sim stack 5656)")
    ap.add_argument("--pad-port", type=int, default=0,
                    help="show the gamepad at the bottom of the window, from the pad daemon's "
                         "pad_state PUB on this port (0 = off)")
    ap.add_argument("--gantry-port", type=int, default=0,
                    help="draw the gantry reported by simstack_gantry.py on this port (0 = off)")
    ap.add_argument("--idle-pose", default="stand_settled",
                    help="sim_init_poses.yaml pose shown until the sim sends telemetry")
    ap.add_argument("--status-file", default="",
                    help="with --pad-port: show this file's last line when it says REFUSED")
    args = ap.parse_args()

    import zmq
    import mujoco
    import mujoco.viewer as mjv
    from gear_sonic.utils.teleop.zmq.robot_pose_zmq import unpack_robot_pose
    from gear_sonic.utils.teleop.zmq.zmq_packed_message_decoder import unpack_message

    ctx = zmq.Context.instance()
    pose = ctx.socket(zmq.SUB)
    pose.connect(f"tcp://{args.host}:{args.pose_port}")
    pose.setsockopt(zmq.SUBSCRIBE, b"robot_pose")
    pose.setsockopt(zmq.CONFLATE, 0)
    debug = ctx.socket(zmq.SUB)
    debug.connect(f"tcp://{args.host}:{args.debug_port}")
    debug.setsockopt_string(zmq.SUBSCRIBE, "x2_debug")

    hand_layout = None
    hand_sub = None
    if args.with_omnihand:
        sys.path.insert(0, str(REPO))
        from gear_sonic.scripts.compose_x2_with_omnihand import (
            build_x2_with_omnihand_spec, apply_active_hand_qpos)
        _, model, hand_layout = build_x2_with_omnihand_spec()
        hand_sub = ctx.socket(zmq.SUB)
        hand_sub.connect(f"tcp://{args.host}:{args.hand_pose_port}")
        hand_sub.setsockopt_string(zmq.SUBSCRIBE, "pose")
        print(f"[mirror] OmniHand composed; fingers from pose wire :{args.hand_pose_port}", flush=True)
    else:
        model = mujoco.MjModel.from_xml_path(args.mjcf)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # x2_debug body_q is in the plain x2_ultra.xml joint order (31). In the
    # composed model the hand joints sit INSIDE the tree (left hand before
    # the right arm), so map every body joint to its qpos address by name.
    plain = mujoco.MjModel.from_xml_path(args.mjcf)
    body_names = [plain.joint(i).name for i in range(1, plain.njnt)]   # skip the free joint
    nq_joints = len(body_names)
    body_qadr = np.array([model.joint(n).qposadr[0] for n in body_names], int)
    try:
        data.qpos[:] = idle_qpos(model, body_qadr, body_names, args.idle_pose)
        mujoco.mj_forward(model, data)
    except Exception as e:  # noqa: BLE001 -- cosmetic only, never block the window
        print(f"[mirror] idle pose {args.idle_pose!r} not applied: {e}", flush=True)
    hand_q = {"left": None, "right": None}
    print(f"[mirror] {Path(args.mjcf).name}: nq={model.nq} "
          f"(7 free + {nq_joints} joints); robot_pose :{args.pose_port} "
          f"x2_debug :{args.debug_port} — read-only mirror, sim unaffected",
          flush=True)

    hud = None
    if args.pad_port:
        from gear_sonic.scripts.pad_hud import PadHud, sim_state_text
        hud = PadHud(ctx, args.host, args.pad_port, args.status_file)
        print(f"[mirror] gamepad overlay from pad_state :{args.pad_port}", flush=True)
    hud_view = None
    gantry, gantry_sub = {"tight": True, "x": 0.0, "y": 0.0, "yaw": 0.0}, None
    if args.gantry_port:
        gantry_sub = ctx.socket(zmq.SUB)
        gantry_sub.setsockopt_string(zmq.SUBSCRIBE, "gantry")
        gantry_sub.connect(f"tcp://{args.host}:{args.gantry_port}")
    t_gantry = 0.0
    torso_id = model.body("torso_link").id
    debug_fields, t_debug = None, 0.0

    pelvis = None
    body_q = None
    t_last_msg = 0.0
    with mjv.launch_passive(model, data) as viewer:
        if hud is not None:      # whole robot above the overlay, camera follows it
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("pelvis").id
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 4.6, 150, -10
        while viewer.is_running():
            # drain both subs to newest
            while True:
                try:
                    payload = unpack_robot_pose(pose.recv(zmq.NOBLOCK))
                    pelvis = np.asarray(payload["pelvis_qpos_wxyz"], float)
                    t_last_msg = time.monotonic()
                except zmq.Again:
                    break
                except Exception:
                    pass
            while True:
                try:
                    f = unpack_message(debug.recv(zmq.NOBLOCK),
                                       expected_topic="x2_debug").fields
                    debug_fields, t_debug = f, time.monotonic()
                    bq = f.get("body_q")
                    if bq is not None:
                        body_q = np.asarray(bq, float).ravel()[:nq_joints]
                        t_last_msg = time.monotonic()
                except zmq.Again:
                    break
                except Exception:
                    pass
            if hand_sub is not None:
                while True:
                    try:
                        f = unpack_message(hand_sub.recv(zmq.NOBLOCK), expected_topic="pose").fields
                        for side, key in (("left", "left_hand_joints"), ("right", "right_hand_joints")):
                            v = f.get(key)
                            if v is not None and np.asarray(v).size == 10:
                                hand_q[side] = np.asarray(v, float).ravel()
                    except zmq.Again:
                        break
                    except Exception:
                        pass
            if pelvis is not None:
                data.qpos[0:7] = pelvis
            if body_q is not None and body_q.shape[0] == nq_joints:
                data.qpos[body_qadr] = body_q
            if hand_layout is not None and (hand_q["left"] is not None or hand_q["right"] is not None):
                try:
                    apply_active_hand_qpos(data, hand_layout, left_active=hand_q["left"],
                                           right_active=hand_q["right"])
                except Exception:
                    pass
            mujoco.mj_forward(model, data)
            if gantry_sub is not None:
                while gantry_sub.poll(0):
                    try:
                        gantry = json.loads(gantry_sub.recv_multipart()[-1])
                        t_gantry = time.monotonic()
                    except ValueError:
                        pass
                # a running sim without a gantry reporting has nothing holding the robot
                held = time.monotonic() - t_gantry < 1.0 or time.monotonic() - t_debug > 1.5
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    if held:
                        draw_gantry(viewer.user_scn, data.xpos[torso_id].copy(),
                                    data.xmat[torso_id].reshape(3, 3).copy(), data.qpos[3:7].copy(), gantry)
            if hud is not None:
                hud.poll()
                img, changed = hud.image(sim_state_text(debug_fields, time.monotonic() - t_debug))
                vp = viewer.viewport
                view = (vp.left, vp.bottom, vp.width, vp.height) if vp is not None else None
                if view and vp.width >= img.shape[1] and (changed or view != hud_view):
                    hud_view = view
                    rect = mujoco.MjrRect(vp.left + (vp.width - img.shape[1]) // 2, vp.bottom + 10,
                                          img.shape[1], img.shape[0])
                    viewer.set_images((rect, img))
            viewer.sync()
            stale = time.monotonic() - t_last_msg
            if t_last_msg and stale > 2.0:
                print(f"\r[mirror] telemetry stale {stale:.0f}s "
                      f"(stack down?)   ", end="", flush=True)
            time.sleep(1.0 / 60.0)
    print("\n[mirror] viewer closed (sim keeps running).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
