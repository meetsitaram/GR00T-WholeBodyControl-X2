# The `no-mc` branch: SONIC without AgiBot's motion controller

> **Hold the robot at start and at stop.** It is in damping mode when SONIC takes it, and in damping mode
> again when SONIC ends (stop, crash of the launch script, closed terminal). Nothing
> catches it and MC is never restarted.

| | `main` | `no-mc` (gamepad start) |
|---|---|---|
| Before the start | MC stands the robot up | MC may be in any mode, or off |
| Takeover | when MC's stop request is answered | when nobody has commanded the joints for 0.3 s |
| First thing SONIC does | the policy, from MC's stand | damping mode |
| Standing up | MC | SONIC's own assisted stand-up |
| After SONIC ends | MC is restarted and stands | damping mode, MC stays off |

## Starting

1. Hang the robot on the gantry or hold it. Feet on the ground, knees may be bent.
2. Hold L1+R1+L2+R2 for 3 s, let go of all four, then press Y. A Y pressed (or touched)
   before they are let go does not count.
3. Two long buzzes: SONIC has the robot. It is in damping mode for a moment, then **at once** starts
   to ease to the stand pose, from any angle: no joint is sent faster than 0.5 rad/s, so
   about 5 s from bent knees. It waits for a joint that is held back. Help it up.
4. Once it is upright and settled, the policy takes over.
   Let go then. If it is not standing within 20 s it goes into damping mode again.

**Once it is in damping mode again (e-stop, fall, failed stand-up) it stays in damping mode until you start it
again**: release the e-stop if you used it, then do the same launch gesture. Holding it
upright is not enough. A gesture while the e-stop is still set, or while SONIC is standing,
is refused (three short buzzes) and forgotten. The stand pose is SONIC's own
(`configs/x2_sonic_stand_pose.yaml`), not MC's.

Three short buzzes: refused. If MC does not stop within 30 s, SONIC exits without
sending a single command and MC keeps the robot.

## E-stop

It works while in damping mode, during the stand-up and while the policy runs. It needs the planner:
until pose frames arrive, SONIC stays in damping mode and does not stand up. **Clearing an e-stop
moves nothing**: the robot stays in damping mode until the next launch gesture. Before SONIC has the
robot (the first seconds of the start), the pad e-stop does nothing.

## Why

On AimDK v1.0 (2026-12-24) MC stopped, but the answer to the stop request most likely came
after the script's 5 s limit. The script gave up, SONIC never took over, and the robot stayed
rigid in MC's last pose with nothing balancing it.

## Scope

Only the gamepad start (`x2_pc2/start_x2_deploy_ritual.sh`) passes `--no-mc`. Starting
`deploy_x2.sh` or `x2_pc2_daemons.sh` by hand still uses the MC handover unless you add
`--no-mc`. Stopping a pad-started SONIC with `x2_pc2_daemons.sh stop` ends in damping mode.
