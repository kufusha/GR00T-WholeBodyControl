from decoupled_wbc.control.teleop.solver.hand.g1_gripper_ik_solver import (
    Revo2TriggerSolver,
)


# initialize hand ik solvers for g1 robot
def instantiate_g1_hand_ik_solver():
    left_hand_ik_solver = Revo2TriggerSolver(side="left")
    right_hand_ik_solver = Revo2TriggerSolver(side="right")
    return left_hand_ik_solver, right_hand_ik_solver
