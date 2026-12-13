import unittest

import numpy as np

from padpose.experiment import public_results, run_experiment
from padpose.geometry import Pose
from padpose.metrics import aggregate, breakdown, is_success, pose_errors


class TestMetrics(unittest.TestCase):
    def test_perfect_estimate_zero_errors(self):
        pose = Pose(1.0, -2.0, 5.0, 0.4)
        err = pose_errors(pose, pose)
        self.assertTrue(err["detected"])
        self.assertEqual(err["radial_m"], 0.0)
        self.assertEqual(err["altitude_err_pct"], 0.0)
        self.assertEqual(err["yaw_err_deg"], 0.0)
        self.assertTrue(is_success(err))

    def test_missing_estimate_is_failure_not_zero(self):
        err = pose_errors(Pose(0.0, 0.0, 5.0, 0.0), None)
        self.assertFalse(err["detected"])
        self.assertFalse(is_success(err))
        agg = aggregate([err])
        self.assertEqual(agg["detection_rate"], 0.0)
        self.assertEqual(agg["success_rate"], 0.0)
        self.assertNotIn("mae_radial_m", agg)

    def test_yaw_error_wraps_around_pi(self):
        truth = Pose(0.0, 0.0, 5.0, np.pi - 0.05)
        est = Pose(0.0, 0.0, 5.0, -np.pi + 0.05)
        err = pose_errors(truth, est)
        self.assertAlmostEqual(abs(err["yaw_err_deg"]),
                               np.degrees(0.1), places=6)

    def test_aggregate_known_values(self):
        truth = Pose(0.0, 0.0, 4.0, 0.0)
        errors = [pose_errors(truth, Pose(0.1, 0.0, 4.4, np.radians(5))),
                  pose_errors(truth, Pose(-0.1, 0.0, 3.6, np.radians(-5))),
                  pose_errors(truth, None)]
        agg = aggregate(errors)
        self.assertEqual(agg["n_scenes"], 3)
        self.assertAlmostEqual(agg["detection_rate"], 2 / 3, places=4)
        self.assertAlmostEqual(agg["mae_x_m"], 0.1, places=9)
        self.assertAlmostEqual(agg["mae_altitude_pct"], 10.0, places=9)
        self.assertAlmostEqual(agg["bias_altitude_pct"], 0.0, places=9)
        self.assertAlmostEqual(agg["mae_yaw_deg"], 5.0, places=9)
        # Both detected scenes succeed; success is over ALL scenes.
        self.assertAlmostEqual(agg["success_rate"], 2 / 3, places=4)

    def test_breakdown_groups_by_bin(self):
        records = [
            {"altitude": 3.0, "error": pose_errors(Pose(0, 0, 3, 0),
                                                  Pose(0, 0, 3, 0))},
            {"altitude": 8.0, "error": pose_errors(Pose(0, 0, 8, 0), None)},
        ]
        rows = breakdown(records, "altitude",
                         [(2.5, 4.0, "low"), (6.0, 9.01, "high")])
        self.assertEqual(rows[0]["success_rate"], 1.0)
        self.assertEqual(rows[1]["success_rate"], 0.0)
        self.assertEqual(rows[1]["n"], 1)


class TestExperiment(unittest.TestCase):
    def test_small_experiment_end_to_end(self):
        results = run_experiment(n_scenes=40, seed=99)
        pub = public_results(results)
        self.assertNotIn("_records", pub)
        self.assertTrue(pub["synthetic"])
        prop = pub["proposed_ransac_circle"]
        base = pub["baseline_bright_centroid_no_yaw"]
        self.assertEqual(prop["n_scenes"], 40)
        # Proposed method must clearly beat the no-yaw baseline.
        self.assertGreater(prop["success_rate"], base["success_rate"])
        self.assertLess(prop["mae_radial_m"], 0.15)
        self.assertLess(prop["mae_yaw_deg"], 5.0)
        self.assertEqual(len(pub["proposed_by_altitude"]), 3)
        self.assertEqual(len(pub["proposed_by_occlusion"]), 4)


if __name__ == "__main__":
    unittest.main()
