"""Physical and Gym contracts for manifest-defined five-block tasks."""
import unittest

try:
    import gymnasium
    import mujoco
    import numpy as np
    HAS_DEPS = True
except ImportError:
    HAS_DEPS = False


@unittest.skipUnless(HAS_DEPS, "mujoco and gymnasium required")
class FiveBlocksTests(unittest.TestCase):
    def place(self, env, index, position):
        adr = env.model.jnt_qposadr[env.block_joints[index]]
        env.data.qpos[adr:adr + 3] = position
        env.data.qvel[:] = 0
        mujoco.mj_forward(env.model, env.data)

    def test_gym_reset_and_spaces(self):
        from twin.gym_env import TwinGym
        env = TwinGym("five-block-shuttle")
        obs, _ = env.reset(seed=42)
        self.assertEqual(obs.shape, (55,))
        self.assertEqual(env.action_space.shape, (6,))
        again, _ = env.reset(seed=42)
        np.testing.assert_array_equal(obs, again)
        inner = env._inner
        self.assertEqual(inner.block_positions().shape, (5, 3))
        self.assertEqual(inner.pad_positions().shape, (5, 3))
        self.assertGreater(np.min(np.linalg.norm(inner.block_positions()[:, None, :2] - inner.pad_positions()[None, :, :2], axis=2)), .04)
        _, _, terminated, truncated, info = env.step(np.zeros(6))
        self.assertFalse(terminated or truncated)
        self.assertEqual(info['stage'], 0)

    def test_shuttle_requires_order_and_release(self):
        from twin.five_blocks_env import FiveBlocksTwin
        env = FiveBlocksTwin()
        self.place(env, 0, env.pad_positions()[0])
        _, _, done, info = env.step(np.zeros(6))
        self.assertEqual(info['stage'], 0)
        self.assertFalse(done)
        self.place(env, 0, env.pad_positions()[1])
        _, _, done, info = env.step(np.zeros(6))
        self.assertEqual(info['stage'], 1)
        self.assertFalse(done)
        self.place(env, 0, env.pad_positions()[0])
        _, _, done, info = env.step(np.zeros(6))
        self.assertTrue(done)
        self.assertTrue(info['success'])

    def test_stack_requires_height_and_open_gripper(self):
        from twin.five_blocks_env import FiveBlocksTwin, BLOCK_SIZE
        env = FiveBlocksTwin(skill='five-block-stack')
        target = env.block_positions()[1] + [0, 0, BLOCK_SIZE]
        self.place(env, 0, target)
        env.data.qpos[env.model.jnt_qposadr[env.joint_ids[5]]] = 0
        env.data.ctrl[env.act_ids[5]] = 0
        _, _, done, _ = env.step(np.zeros(6))
        self.assertFalse(done)
        env.data.qpos[env.model.jnt_qposadr[env.joint_ids[5]]] = 1.2
        env.data.ctrl[env.act_ids[5]] = 1.2
        self.place(env, 0, target)
        _, _, done, info = env.step(np.zeros(6))
        self.assertTrue(done)
        self.assertTrue(info['success'])

    def test_horizon_truncates(self):
        from twin.gym_env import TwinGym
        env = TwinGym('five-block-stack')
        env._inner.steps = env._inner.horizon - 1
        _, _, terminated, truncated, _ = env.step(np.zeros(6))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
