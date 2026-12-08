import unittest

import numpy as np

from support_geometry import foot_support_center


class SupportCenterTest(unittest.TestCase):
    def test_lifted_foot_cannot_pull_the_target(self):
        np.testing.assert_allclose(foot_support_center([[-.2, 0], [.2, 0]],
                                   [[-.22, .02], [-.18, .02]]), [-.2, .02])

    def test_centroid_stays_within_triangular_support(self):
        result = foot_support_center([[0, 0], [2, 2]], [[0, 0], [1, 0], [0, 1]])
        np.testing.assert_allclose(result, [1/3, 1/3])
        self.assertLessEqual(sum(result), 1)

    def test_dual_support(self):
        np.testing.assert_allclose(foot_support_center([[-.2, 0], [.2, 0]],
                                   [[-.2, 0], [.2, 0], [.2, 0]]), [0, 0])

    def test_airborne_fallback(self):
        np.testing.assert_allclose(foot_support_center([[-.1, 0], [.3, .4]], []), [.1, .2])


if __name__ == "__main__":
    unittest.main()
