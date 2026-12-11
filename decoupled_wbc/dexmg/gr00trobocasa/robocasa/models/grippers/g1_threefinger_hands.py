"""Revo2 six-motor hands mounted on G1 (filenames kept for scene references)."""
import numpy as np
from robosuite.models.grippers.gripper_model import GripperModel
from robosuite.models.grippers import register_gripper
from robosuite.utils.mjcf_utils import xml_path_completion
import robocasa.models


class _Revo2Hand(GripperModel):
    side = "left"

    def __init__(self, idn=0):
        super().__init__(xml_path_completion(
            f"robots/unitree_g1/g1_threefinger_{self.side}_hand.xml",
            root=robocasa.models.assets_root), idn=idn)

    def format_action(self, action):
        # Internal actuator targets in radians; the WBC adapter supplies triggers.
        value = np.asarray(action)
        if value.shape != (6,) or not np.isfinite(value).all():
            raise ValueError("Revo2 requires six finite internal motor targets")
        return value

    @property
    def init_qpos(self):
        return np.zeros(11)  # Six motors and five passive mimic joints.

    @property
    def dof(self):
        return 6

    @property
    def _important_geoms(self):
        tips = [f"{self.side}_hand_{finger}_distal_link_col" for finger in
                ("thumb", "index", "middle", "ring", "pinky")]
        return {"left_finger": tips[:1], "left_fingerpad": tips[:1],
                "right_finger": tips[1:], "right_fingerpad": tips[1:]}


@register_gripper
class Revo2LeftHand(_Revo2Hand):
    side = "left"


@register_gripper
class Revo2RightHand(_Revo2Hand):
    side = "right"
