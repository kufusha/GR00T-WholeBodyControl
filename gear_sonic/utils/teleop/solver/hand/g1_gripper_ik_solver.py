"""Revo2 hand input adapter. No finger-pose IK is used."""
from gear_sonic.utils.revo2 import trigger
from gear_sonic.utils.teleop.solver.solver import Solver


class Revo2TriggerSolver(Solver):
    def __init__(self, side):
        self.side = side

    def register_robot(self, robot):
        pass

    def __call__(self, hand_data):
        return trigger(hand_data["trigger"])
