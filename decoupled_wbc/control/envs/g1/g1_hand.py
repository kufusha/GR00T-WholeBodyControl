"""Revo2 hand: six normalized measurements, one trigger action."""
import gymnasium as gym
import numpy as np
from decoupled_wbc.control.base.env import Env
from decoupled_wbc.control.envs.g1.utils.command_sender import HandCommandSender
from decoupled_wbc.control.envs.g1.utils.state_processor import HandStateProcessor


class Revo2Hand(Env):
    def __init__(self, is_left=True):
        super().__init__()
        self.hand_state_processor = HandStateProcessor(is_left)
        self.hand_command_sender = HandCommandSender(is_left)

    def observe(self):
        state = self.hand_state_processor._prepare_low_state()
        valid = state is not None
        if not valid:
            state = np.zeros((3, 6))
        sender = self.hand_command_sender
        return {"hand_q": state[0], "hand_speed": state[1], "hand_current": state[2],
                "hand_state_valid": valid, "hand_target": sender.target.copy(),
                "hand_target_valid": sender.target_valid,
                "hand_trigger": sender.last_trigger.copy()}

    def queue_action(self, action):
        self.hand_command_sender.send_command(
            action.get("trigger"), self.hand_state_processor._prepare_low_state() is not None
        )

    def observation_space(self):
        return gym.spaces.Dict({"hand_q": gym.spaces.Box(0., 1., (6,), dtype=np.float64),
                                "hand_speed": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float64),
                                "hand_current": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float64),
                                "hand_state_valid": gym.spaces.Discrete(2),
                                "hand_target": gym.spaces.Box(0., 1., (6,), dtype=np.float64),
                                "hand_target_valid": gym.spaces.Discrete(2),
                                "hand_trigger": gym.spaces.Box(0., 1., (1,), dtype=np.float64)})

    def action_space(self):
        return gym.spaces.Dict({"trigger": gym.spaces.Box(0., 1., (1,), dtype=np.float64)})

    def calibrate_hand(self):
        # Revo2 uses absolute SDK positions. Re-arm without moving any fingers.
        self.hand_command_sender.sequence.reset()
