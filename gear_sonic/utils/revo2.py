"""Revo2 wire units and trigger sequence shared by collection, inference and sim.

DDS order is thumb flexion, thumb opposition, index, middle, ring, little.
Positions are normalized SDK values, not radians. The endpoint conversion is
the linear mapping used by revo2_inspire_driver; it is not a measured calibration.
"""

import time

import numpy as np

MOTOR_SUFFIXES = (
    "thumb_proximal_joint", "thumb_metacarpal_joint", "index_proximal_joint",
    "middle_proximal_joint", "ring_proximal_joint", "pinky_proximal_joint",
)
JOINT_MAX = np.array([1.04720, 1.55334, 1.41, 1.41, 1.41, 1.41])
THUMB_POSE = np.array([0., 1., 0., 0., 0., 0.])
GRASP_POSE = np.array([.433, 1., .334, .347, .359, .309])
STATE_SLICES = {
    "left_leg": (0, 6), "right_leg": (6, 12), "waist": (12, 15),
    "left_arm": (15, 22), "right_arm": (22, 29),
    "left_hand": (29, 35), "right_hand": (35, 41),
}


def motor_joint_names(side):
    return [f"{side}_hand_{suffix}" for suffix in MOTOR_SUFFIXES]


def vector(value, size, name, normalized=False):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} requires {size} finite values, got {result.shape}")
    if normalized and ((result < 0).any() or (result > 1).any()):
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def trigger(value):
    """Validate one trigger; reject old joint commands instead of broadcasting."""
    result = np.asarray(value)
    if result.shape == (1, 1):
        result = result[0]
    return vector(result, 1, "Revo2 trigger", normalized=True)


def observation_state(message):
    """Stable dataset order: body SDK 29, left motor 6, right motor 6."""
    for side in ("left", "right"):
        if not message.get(f"{side}_hand_state_valid", False):
            raise ValueError(f"{side} Revo2 state is missing or stale")
    return np.concatenate([
        vector(message["body_q"], 29, "body_q"),
        vector(message["left_hand_q"], 6, "left_hand_q", True),
        vector(message["right_hand_q"], 6, "right_hand_q", True),
    ])


def action_state(message):
    return np.concatenate([
        vector(message["last_action"], 29, "last_action"),
        trigger(message["last_left_hand_action"]),
        trigger(message["last_right_hand_action"]),
    ])


def configuration_from_state(robot_model, state):
    """Convert raw motor values to the FK model, including its mimic joints."""
    state = vector(state, 41, "observation.state")
    return robot_model.get_configuration_from_actuated_joints(
        body_actuated_joint_values=state[:29],
        left_hand_actuated_joint_values=state[29:35] * JOINT_MAX,
        right_hand_actuated_joint_values=state[35:41] * JOINT_MAX,
    )


class Revo2Trigger:
    """Same release/prepare/wait/grasp sequence as scripts/revo2_trigger.py."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.armed = False
        self.thumb_started = None
        self.last_level = -1
        self.last_sent = 0.

    def update(self, value, now=None):
        value = float(trigger([value])[0])
        now = time.monotonic() if now is None else now
        if not self.armed:
            self.armed = value <= .03
            return None
        if self.thumb_started is None:
            if value >= .06:
                self.thumb_started = now
                self.last_level = 0
                return THUMB_POSE.copy()
            return None
        if value <= .03:
            self.thumb_started = None
            self.last_level = -1
            return np.zeros(6)
        if now - self.thumb_started < .7 or now - self.last_sent < .05:
            return None
        level = round(max(0., (value - .06) / .94) * 100) * 10
        if level == self.last_level:
            return None
        self.last_level = level
        self.last_sent = now
        return THUMB_POSE + level / 1000 * (GRASP_POSE - THUMB_POSE)
