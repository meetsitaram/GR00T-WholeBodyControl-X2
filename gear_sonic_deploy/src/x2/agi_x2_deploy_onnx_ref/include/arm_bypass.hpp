/**
 * @file arm_bypass.hpp
 * @brief Manipulation-mode override: drive whole arms straight from the ZMQ reference.
 *
 * SONIC is a motion-tracking policy: under contact load (pressing a button, pushing a lever) its arm
 * targets yield centimetres away from the reference, and precise reaching is pose-dependent (3-17 cm
 * fingertip error measured in sim against IK references). For manipulation the arm on the working
 * side should follow the IK reference exactly, while SONIC keeps balancing legs + torso.
 *
 * Same architecture and gating as the wrist bypass (wrist_bypass.hpp): CLI-gated
 * (``--arm-bypass {off,left,right,both}``, default off), requires ``--input-type=zmq``, and the
 * override sits BEFORE the safety stack so soft-start blend, ``--max-target-dev`` clamp and the
 * tilt-trip force-to-default branch still apply uniformly. The tokenizer obs is unchanged (SONIC
 * still sees the full reference); only the final per-tick PD target of the bypassed arm joints is
 * replaced. Stiffness under load still comes from the arm PD gains (``--kp-scale-shoulder/elbow``).
 *
 * Lives in its own header so the unit test can exercise the override loop without ROS 2 / ONNX.
 */
#ifndef AGI_X2_ARM_BYPASS_HPP
#define AGI_X2_ARM_BYPASS_HPP

#include "policy_parameters.hpp"
#include "reference_motion.hpp"

#include <array>
#include <cmath>

namespace agi_x2 {

/// MJ-order arm joint indices: shoulder pitch/roll/yaw, elbow, wrist yaw/pitch/roll.
inline constexpr std::array<int, 7> kLeftArmMjDofs  = {15, 16, 17, 18, 19, 20, 21};
inline constexpr std::array<int, 7> kRightArmMjDofs = {22, 23, 24, 25, 26, 27, 28};

/// Override ``target_pos_mj`` with ``ref.joint_pos_mj`` on the selected arm(s). Returns the largest
/// absolute delta between the policy's target and the reference over the overridden slots (the
/// "how hard is SONIC being overruled" indicator). No global state.
inline double ApplyArmBypass(std::array<double, NUM_DOFS>& target_pos_mj,
                             const ReferenceFrame&         ref,
                             bool                          left,
                             bool                          right)
{
  double max_delta = 0.0;
  auto apply = [&](const std::array<int, 7>& dofs) {
    for (const int mj : dofs) {
      const double delta = std::fabs(target_pos_mj[mj] - ref.joint_pos_mj[mj]);
      if (delta > max_delta) max_delta = delta;
      target_pos_mj[mj] = ref.joint_pos_mj[mj];
    }
  };
  if (left)  apply(kLeftArmMjDofs);
  if (right) apply(kRightArmMjDofs);
  return max_delta;
}

}  // namespace agi_x2

#endif  // AGI_X2_ARM_BYPASS_HPP
