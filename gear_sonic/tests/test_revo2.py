"""Run with .venv_teleop/bin/python -m unittest discover -s gear_sonic/tests."""
import copy
import ast
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import yaml

from gear_sonic.data.features_sonic_vla import (
    build_proprioception_frame, get_features_sonic_vla, get_g1_robot_model,
    get_modality_config_sonic_vla,
)
from gear_sonic.scripts.run_vla_inference import pack_latent_action_message
from gear_sonic.utils.inference.vla_utils import prepare_observation_for_eval
from gear_sonic.utils.revo2 import (
    GRASP_POSE, JOINT_MAX, Revo2Trigger, THUMB_POSE, configuration_from_state, trigger, vector,
)
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_planner_message

ROOT = Path(__file__).resolve().parents[2]


def sample_state():
    return dict(body_q=np.arange(29) / 100, last_action=np.arange(29) / 200,
                left_hand_q=np.arange(6) / 10, right_hand_q=np.arange(6) / 20,
                left_hand_dq=np.arange(6) / 30, right_hand_dq=np.arange(6) / 40,
                last_left_hand_action=[.35], last_right_hand_action=[.75],
                left_hand_state_valid=True, right_hand_state_valid=True,
                hand_current=np.arange(12) / 100, hand_target=np.tile(GRASP_POSE, 2),
                hand_target_valid=[1., 1.])


class Revo2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = get_g1_robot_model()

    def test_sequence_and_independent_hands(self):
        left, right = Revo2Trigger(), Revo2Trigger()
        self.assertIsNone(left.update(1., 10.))
        self.assertIsNone(left.update(0., 10.1))
        np.testing.assert_equal(left.update(.53, 10.2), THUMB_POSE)
        self.assertIsNone(left.update(.53, 10.89))
        np.testing.assert_allclose(left.update(.53, 10.91), (THUMB_POSE + GRASP_POSE) / 2)
        self.assertIsNone(left.update(1., 10.93))
        np.testing.assert_equal(left.update(1., 11.), GRASP_POSE)
        np.testing.assert_equal(left.update(.03, 11.01), np.zeros(6))
        self.assertIsNone(right.update(.8, 11.))
        left.reset()
        self.assertIsNone(left.update(.8, 12.))

    def test_invalid_trigger_rejected(self):
        for value in (float('nan'), float('inf'), -.01, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Revo2Trigger().update(value)

    def test_collection_and_inference_share_layout(self):
        msg = sample_state()
        original = copy.deepcopy(msg)
        frame = build_proprioception_frame(self.model, msg)
        features = get_features_sonic_vla(self.model)
        for key, value in frame.items():
            self.assertEqual(value.shape, tuple(features[key]['shape']), key)
            self.assertEqual(str(value.dtype), features[key]['dtype'], key)
        obs = prepare_observation_for_eval(self.model, {'q': frame['observation.state']})
        modalities = get_modality_config_sonic_vla(self.model)
        for side in ('left', 'right'):
            np.testing.assert_equal(obs['state'][side + '_hand'], msg[side + '_hand_q'])
            spec = modalities['state'][side + '_hand']
            np.testing.assert_equal(frame['observation.state'][spec['start']:spec['end']], msg[side + '_hand_q'])
            np.testing.assert_equal(msg[side + '_hand_q'], original[side + '_hand_q'])
        np.testing.assert_allclose(frame['action.wbc'][-2:], [.35, .75])
        self.assertEqual(self.model.num_joints, 51)
        q = configuration_from_state(self.model, frame['observation.state'])
        np.testing.assert_allclose(self.model.get_hand_actuated_joints(q, 'left'), msg['left_hand_q'] * JOINT_MAX)
        for dependent, driver, multiplier, offset in self.model._mimic_joints:
            self.assertAlmostEqual(q[dependent], q[driver] * multiplier + offset)

    def test_invalid_or_stale_state_not_recorded(self):
        for updates in ({'left_hand_q': np.zeros(7)}, {'right_hand_q': np.zeros(1)},
                        {'right_hand_state_valid': False}, {'left_hand_q': np.full(6, np.nan)},
                        {'last_left_hand_action': np.zeros(7)}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                build_proprioception_frame(self.model, {**sample_state(), **updates})

    def test_saved_action_expands_for_replay(self):
        # Run the actual decoder without importing the ROS/RoboCasa application.
        source = ast.parse((ROOT / 'decoupled_wbc/control/main/teleop/playback_sync_sim_data.py').read_text())
        function = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'decode_action')
        scope = {'trigger': trigger, 'vector': vector}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<playback decoder>', 'exec'), scope)
        action = np.r_[np.arange(29) / 100, .35, .75]
        decoded = scope['decode_action'](self.model, action)
        self.assertEqual(decoded['q'].shape, (51,))
        np.testing.assert_equal(self.model.get_body_actuated_joints(decoded['q']), action[:29])
        np.testing.assert_equal(decoded['left_hand_trigger'], [.35])
        np.testing.assert_equal(decoded['right_hand_trigger'], [.75])
        for invalid in (np.zeros(43), np.r_[np.zeros(29), 1.1, 0.]):
            with self.assertRaises(ValueError):
                scope['decode_action'](self.model, invalid)

    def test_trigger_packets_and_old_shape_rejection(self):
        packet = pack_latent_action_message(np.zeros(64), np.array([0]), np.array([.2]), np.array([[.8]]))
        header = json.loads(packet[4:1028].rstrip(b'\0'))
        hands = [f for f in header['fields'] if 'hand' in f['name']]
        self.assertEqual([f['shape'] for f in hands], [[1, 1], [1, 1]])
        for value in (np.zeros(7), np.zeros((2, 1)), np.array([np.inf])):
            with self.assertRaises(ValueError):
                pack_latent_action_message(np.zeros(64), np.array([0]), value)
            with self.assertRaises(ValueError):
                build_planner_message(0, [0]*3, [1, 0, 0], left_hand_position=value)

    def test_headless_sim_uses_named_active_joints(self):
        from gear_sonic.utils.mujoco_sim.base_sim import DefaultEnv
        from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_ as MotorCmd
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
        with open(ROOT / 'gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml') as f:
            config = yaml.safe_load(f)
        config['enable_waist'] = True
        env = DefaultEnv(config)
        bridge = SimpleNamespace(num_body_motor=29, num_hand_motor=6, low_cmd=None, joystick=None, PublishLowState=lambda obs: None)
        for side in ('left', 'right'):
            cmds = MotorCmds_([MotorCmd() for _ in range(6)])
            for motor, value in zip(cmds.cmds, GRASP_POSE if side == 'left' else np.zeros(6)):
                motor.q, motor.dq = float(value), 1.
            setattr(bridge, side + '_hand_cmd', cmds)
            setattr(bridge, side + '_hand_cmd_lock', threading.Lock())
        env.set_unitree_bridge(bridge)
        self.assertEqual(env.mj_model.nu, 41)
        self.assertEqual(len(set(env.body_actuators) | set(env.left_hand_actuators) | set(env.right_hand_actuators)), 41)
        for _ in range(50):
            env.sim_step()
        self.assertTrue(np.isfinite(env.mj_data.qpos).all())
        obs = env.prepare_obs()
        self.assertEqual(obs['left_hand_q'].shape, (6,))
        self.assertGreater(np.linalg.norm(env._hand_targets['left']), 0)
        np.testing.assert_equal(env._hand_targets['right'], np.zeros(6))
        # Change-only hand commands must never stall a synchronous body step.
        bridge.low_cmd = SimpleNamespace(motor_cmd=[SimpleNamespace(q=0.) for _ in range(29)])
        bridge.low_cmd_lock = threading.Lock()
        bridge.new_low_cmd, bridge.new_left_hand_cmd, bridge.new_right_hand_cmd = True, False, False
        bridge.cmd_received = lambda: True
        action, ready, fresh = UnitreeSdk2Bridge.GetAction(bridge)
        self.assertEqual(action.shape, (41,))
        self.assertTrue(ready and fresh)

    def test_legacy_sender_uses_revo2_dds_order(self):
        from decoupled_wbc.control.envs.g1.utils.command_sender import HandCommandSender
        with patch('decoupled_wbc.control.envs.g1.utils.command_sender.ChannelPublisher') as publisher:
            publisher.return_value.Write.return_value = True
            sender = HandCommandSender(is_left=False)
            self.assertEqual(publisher.call_args.args[0], 'rt/brainco/right/cmd')
            with patch('decoupled_wbc.control.utils.revo2.time.monotonic', side_effect=[10., 10.1, 10.81]):
                sender.send_command([0.])
                sender.send_command([1.])
                sender.send_command([.53])
            calls = publisher.return_value.Write.call_args_list
            self.assertEqual(len(calls), 2)
            np.testing.assert_equal([m.q for m in calls[0].args[0].cmds], THUMB_POSE)
            np.testing.assert_allclose([m.q for m in calls[1].args[0].cmds], (THUMB_POSE + GRASP_POSE) / 2)
            sender.send_command([1.], available=False)
            self.assertFalse(sender.target_valid)
            self.assertFalse(sender.sequence.armed)

    def test_vectorized_training_sequence_matches_runtime(self):
        # Exercise the actual torch adapter without importing Isaac/Omniverse.
        import torch
        source = ast.parse((ROOT / 'gear_sonic/envs/wrapper/manager_env_wrapper.py').read_text())
        methods = [node for cls in source.body if isinstance(cls, ast.ClassDef)
                   for node in cls.body if isinstance(node, ast.FunctionDef)
                   and node.name in ('_setup_finger_primitives', '_convert_primitive_to_finger_actions')]
        scope = {'torch': torch}
        exec(compile(ast.Module(body=methods, type_ignores=[]), '<training Revo2 adapter>', 'exec'), scope)
        env = SimpleNamespace(step_dt=.02, episode_length_buf=torch.ones(1))
        wrapper = SimpleNamespace(device='cpu', env=env)
        scope['_setup_finger_primitives'](wrapper)
        sequences = [Revo2Trigger(), Revo2Trigger()]
        expected = np.zeros((2, 6))
        for step in range(100):
            values = [0., 0.] if step == 0 or step >= 90 else [.53, 1.]
            for side in range(2):
                target = sequences[side].update(values[side], wrapper._revo2_clock)
                if target is not None:
                    expected[side] = target
            result = scope['_convert_primitive_to_finger_actions'](wrapper, torch.tensor([values]))
            np.testing.assert_allclose(result.numpy().reshape(2, 6), expected * JOINT_MAX, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
