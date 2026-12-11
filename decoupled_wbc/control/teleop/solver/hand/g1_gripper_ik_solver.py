"""Revo2 hand input adapter. No finger-pose IK is used."""
from decoupled_wbc.control.utils.revo2 import trigger
from decoupled_wbc.control.teleop.solver.solver import Solver


class Revo2TriggerSolver(Solver):
    def __init__(self, side):
        self.side = side

    def register_robot(self, robot):
        pass

    def __call__(self, hand_data):
        return trigger(hand_data["trigger"])
