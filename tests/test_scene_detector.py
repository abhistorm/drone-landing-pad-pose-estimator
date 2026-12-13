import unittest

import numpy as np

from padpose.detector import (algebraic_circle_fit, boundary_points,
                              circle_through_3pts, detect_pad, pad_mask,
                              ransac_circle, red_mask)
from padpose.geometry import Camera, Pose, project_point, wrap_angle
from padpose.pose import estimate_pose, estimate_pose_baseline, white_area_fraction
from padpose.scene import PadConfig, SceneParams, render_scene, sample_params

CAM = Camera()
PAD = PadConfig()


def clean_scene(pose, **kwargs):
    params = SceneParams(pose=pose, noise_sigma=0.0, blur=False, **kwargs)
    return render_scene(params, CAM, PAD, np.random.default_rng(0))


class TestScene(unittest.TestCase):
    def test_render_shape_and_dtype(self):
        image, truth = clean_scene(Pose(0.0, 0.0, 4.0, 0.0))
        self.assertEqual(image.shape, (256, 256, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(truth["occlusion_measured"], 0.0)

    def test_render_is_deterministic_with_seed(self):
        params = SceneParams(Pose(0.5, -0.5, 5.0, 1.0), occlusion=0.2)
        a, _ = render_scene(params, CAM, PAD, np.random.default_rng(42))
        b, _ = render_scene(params, CAM, PAD, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)

    def test_pad_centre_pixel_is_white_or_red(self):
        image, _ = clean_scene(Pose(0.0, 0.0, 4.0, 0.0))
        centre = image[127, 127].astype(int)
        # Centre disk is white; the arrow shaft starts at X > 0.10 m.
        self.assertTrue((centre > 200).all())

    def test_arrow_is_red_and_on_plus_x_side_yaw_zero(self):
        image, _ = clean_scene(Pose(0.0, 0.0, 4.0, 0.0))
        red = red_mask(image)
        self.assertGreater(red.sum(), 100)
        vs, us = np.nonzero(red)
        # Yaw 0: pad +X is image-right, arrow centroid right of centre.
        self.assertGreater(us.mean(), CAM.cx + 10)
        self.assertAlmostEqual(vs.mean(), CAM.cy, delta=2.0)

    def test_occlusion_measured_fraction_in_range(self):
        params = SceneParams(Pose(0.0, 0.0, 4.0, 0.0), occlusion=0.3,
                             noise_sigma=0.0, blur=False)
        _, truth = render_scene(params, CAM, PAD, np.random.default_rng(3))
        self.assertGreater(truth["occlusion_measured"], 0.05)
        self.assertLess(truth["occlusion_measured"], 0.6)

    def test_sample_params_within_design_ranges(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            p = sample_params(rng)
            self.assertGreaterEqual(p.pose.altitude, 2.5)
            self.assertLessEqual(p.pose.altitude, 9.0)
            self.assertLessEqual(p.pose.radial_offset,
                                 0.45 * p.pose.altitude + 1e-9)
            self.assertGreaterEqual(p.occlusion, 0.0)
            self.assertLessEqual(p.occlusion, 0.35)


class TestDetector(unittest.TestCase):
    def test_circle_through_3pts_exact(self):
        circ = circle_through_3pts(np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                                   np.array([-1.0, 0.0]))
        self.assertIsNotNone(circ)
        cu, cv, r = circ
        self.assertAlmostEqual(cu, 0.0, places=9)
        self.assertAlmostEqual(cv, 0.0, places=9)
        self.assertAlmostEqual(r, 1.0, places=9)
        self.assertIsNone(circle_through_3pts(
            np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([2.0, 2.0])))

    def test_algebraic_fit_recovers_circle(self):
        theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        pts = np.column_stack([100 + 37 * np.cos(theta),
                               90 + 37 * np.sin(theta)])
        cu, cv, r = algebraic_circle_fit(pts)
        self.assertAlmostEqual(cu, 100.0, places=6)
        self.assertAlmostEqual(cv, 90.0, places=6)
        self.assertAlmostEqual(r, 37.0, places=6)

    def test_ransac_ignores_outlier_boundary(self):
        rng = np.random.default_rng(0)
        theta = rng.uniform(0, 2 * np.pi, 200)
        pts = np.column_stack([128 + 50 * np.cos(theta),
                               128 + 50 * np.sin(theta)])
        outliers = rng.uniform(0, 256, size=(60, 2))  # occlusion edges etc.
        fit = ransac_circle(np.vstack([pts, outliers]), rng)
        self.assertIsNotNone(fit)
        cu, cv, r, _ = fit
        self.assertAlmostEqual(cu, 128.0, delta=1.5)
        self.assertAlmostEqual(cv, 128.0, delta=1.5)
        self.assertAlmostEqual(r, 50.0, delta=1.5)

    def test_detect_clean_overhead_scene(self):
        image, _ = clean_scene(Pose(0.0, 0.0, 4.0, 0.0))
        det = detect_pad(image, np.random.default_rng(0))
        self.assertIsNotNone(det)
        self.assertAlmostEqual(det.centre_uv[0], CAM.cx, delta=1.5)
        self.assertAlmostEqual(det.centre_uv[1], CAM.cy, delta=1.5)
        self.assertAlmostEqual(det.radius_px, 50.0, delta=1.5)  # f*R/h
        self.assertGreater(det.inlier_fraction, 0.8)

    def test_pose_recovery_clean_scenes(self):
        for pose in [Pose(0.0, 0.0, 4.0, 0.0), Pose(0.9, -0.6, 3.5, 2.1),
                     Pose(-1.5, 1.2, 7.0, -1.3), Pose(0.3, 0.4, 8.5, 3.0)]:
            image, _ = clean_scene(pose)
            det = detect_pad(image, np.random.default_rng(0))
            est = estimate_pose(det, CAM, PAD)
            self.assertIsNotNone(est)
            self.assertLess(np.hypot(est.x - pose.x, est.y - pose.y), 0.05)
            self.assertLess(abs(est.altitude - pose.altitude)
                            / pose.altitude, 0.03)
            self.assertLess(abs(np.degrees(wrap_angle(est.yaw - pose.yaw))), 3.0)

    def test_pose_recovery_with_noise_blur_occlusion(self):
        pose = Pose(0.8, 0.5, 5.0, -0.8)
        params = SceneParams(pose, occlusion=0.15, noise_sigma=6.0,
                             blur=True, light_gx=0.18, light_gy=-0.12)
        image, _ = render_scene(params, CAM, PAD, np.random.default_rng(5))
        det = detect_pad(image, np.random.default_rng(5))
        est = estimate_pose(det, CAM, PAD)
        self.assertIsNotNone(est)
        self.assertLess(np.hypot(est.x - pose.x, est.y - pose.y), 0.15)
        self.assertLess(abs(np.degrees(wrap_angle(est.yaw - pose.yaw))), 10.0)

    def test_blank_image_returns_no_detection(self):
        blank = np.full((256, 256, 3), 110, dtype=np.uint8)
        self.assertIsNone(detect_pad(blank, np.random.default_rng(0)))
        self.assertIsNone(estimate_pose_baseline(blank, CAM, PAD))

    def test_baseline_assumes_zero_yaw(self):
        image, _ = clean_scene(Pose(0.5, 0.0, 4.0, 1.2))
        est = estimate_pose_baseline(image, CAM, PAD)
        self.assertIsNotNone(est)
        self.assertEqual(est.yaw, 0.0)

    def test_white_area_fraction(self):
        # Rings: centre .25^2 + (.65^2-.45^2) + (1-.85^2) = 0.56 of disk.
        self.assertAlmostEqual(white_area_fraction(PAD), 0.56, places=9)

    def test_pad_mask_excludes_blue_corners_and_ground(self):
        image, _ = clean_scene(Pose(0.0, 0.0, 4.0, 0.0))
        mask = pad_mask(image)
        # Corner marker at (0.92, 0.92) m -> project and check not in mask.
        u, v = project_point((0.92, 0.92), Pose(0.0, 0.0, 4.0, 0.0), CAM)
        self.assertFalse(mask[int(round(v)), int(round(u))])
        # Mask area close to disk area pi * 50^2.
        self.assertAlmostEqual(mask.sum(), np.pi * 50 ** 2, delta=400)

    def test_boundary_points_lie_on_circle(self):
        image, _ = clean_scene(Pose(0.0, 0.0, 4.0, 0.0))
        pts = boundary_points(pad_mask(image))
        dist = np.hypot(pts[:, 0] - CAM.cx, pts[:, 1] - CAM.cy)
        self.assertTrue((np.abs(dist - 50.0) < 2.0).mean() > 0.95)


if __name__ == "__main__":
    unittest.main()
