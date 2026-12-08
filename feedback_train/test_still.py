import json
import unittest

import mujoco
import numpy as np

import train_still as t


class StandingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xml = t.build(json.loads((t.ROOT / "motor_cloud_support/rig.json").read_text()))

    def test_stance_gate_rejects_stepping_away(self):
        env = t.Balance(self.xml, "quiet")
        env.reset(seed=93000)
        env.state.qpos[0] += .18
        mujoco.mj_forward(env.model, env.state)
        _, _, terminal, finished, detail = env.step(np.zeros(39))
        self.assertTrue(terminal)
        self.assertFalse(finished)
        self.assertEqual(detail["reason"], "left_stance")

    def test_controller_cannot_move_pelvis_directly(self):
        env = t.Balance(self.xml, "quiet")
        obs, _ = env.reset(seed=93001)
        self.assertTrue(env.observation_space.contains(obs))
        self.assertEqual(env.model.nv - env.model.nu, 6)
        env.step(np.ones(39))
        np.testing.assert_allclose(env.state.xfrc_applied, 0)
        self.assertGreaterEqual(env.qidx.min(), 7)


if __name__ == "__main__":
    unittest.main()
