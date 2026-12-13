import unittest

import numpy as np

from padpose.geometry import (Camera, Pose, altitude_from_radius_px,
                              camera_axes, ground_point, pad_radius_px,
                              pose_from_centre_and_yaw, project_point,
                              wrap_angle, yaw_from_heading_vector)

CAM = Camera()


class TestGeometry(unittest.TestCase):
    def test_pad_centre_projects_to_principal_point_when_overhead(self):
        u, v = project_point((0.0, 0.0), Pose(0.0, 0.0, 5.0, 0.7), CAM)
        self.assertAlmostEqual(u, CAM.cx, places=9)
        self.assertAlmostEqual(v, CAM.cy, places=9)

    def test_projection_known_offset_yaw_zero(self):
        # Drone 1 m east of pad at 5 m, yaw 0: pad is 1 m to image-left,
        # i.e. du = -f * 1/5 = -40 px, dv = 0.
        u, v = project_point((0.0, 0.0), Pose(1.0, 0.0, 5.0, 0.0), CAM)
        self.assertAlmostEqual(u, CAM.cx - 40.0, places=9)
        self.assertAlmostEqual(v, CAM.cy, places=9)

    def test_projection_known_offset_yaw_90(self):
        # Yaw +90 deg: image-right points north, image-down points east.
        # Pad 1 m west of drone => 1 m in -down direction => dv = -40.
        u, v = project_point((0.0, 0.0), Pose(1.0, 0.0, 5.0, np.pi / 2), CAM)
        self.assertAlmostEqual(u, CAM.cx, places=9)
        self.assertAlmostEqual(v, CAM.cy - 40.0, places=9)

    def test_project_ground_roundtrip(self):
        pose = Pose(0.8, -1.3, 6.5, -2.0)
        for point in [(0.0, 0.0), (1.0, 0.0), (-0.5, 0.9), (2.0, -1.0)]:
            u, v = project_point(point, pose, CAM)
            back = ground_point(u, v, pose, CAM)
            np.testing.assert_allclose(back, point, atol=1e-9)

    def test_camera_axes_orthonormal(self):
        for yaw in np.linspace(-np.pi, np.pi, 13):
            right, down = camera_axes(yaw)
            self.assertAlmostEqual(np.linalg.norm(right), 1.0, places=12)
            self.assertAlmostEqual(np.linalg.norm(down), 1.0, places=12)
            self.assertAlmostEqual(float(right @ down), 0.0, places=12)

    def test_radius_altitude_inverse(self):
        for h in (2.5, 4.0, 9.0):
            r = pad_radius_px(1.0, h, CAM)
            self.assertAlmostEqual(altitude_from_radius_px(r, 1.0, CAM), h,
                                   places=12)
        self.assertAlmostEqual(pad_radius_px(1.0, 4.0, CAM), 50.0)

    def test_pose_recovery_exact_from_synthetic_detection(self):
        # Feed the exact centre/radius/yaw of a known pose back in.
        for pose in [Pose(0.0, 0.0, 4.0, 0.0), Pose(1.2, -0.7, 5.5, 2.4),
                     Pose(-2.0, 1.5, 8.0, -1.1)]:
            centre = project_point((0.0, 0.0), pose, CAM)
            radius = pad_radius_px(1.0, pose.altitude, CAM)
            got = pose_from_centre_and_yaw(centre, radius, pose.yaw, 1.0, CAM)
            self.assertAlmostEqual(got.x, pose.x, places=9)
            self.assertAlmostEqual(got.y, pose.y, places=9)
            self.assertAlmostEqual(got.altitude, pose.altitude, places=9)
            self.assertAlmostEqual(got.yaw, pose.yaw, places=9)

    def test_wrap_angle(self):
        self.assertAlmostEqual(float(wrap_angle(3 * np.pi)), -np.pi, places=12)
        self.assertAlmostEqual(float(wrap_angle(0.3)), 0.3, places=12)
        self.assertAlmostEqual(float(wrap_angle(-4.0)), -4.0 + 2 * np.pi,
                               places=12)

    def test_yaw_from_heading_vector(self):
        self.assertAlmostEqual(yaw_from_heading_vector(1.0, 0.0), 0.0)
        self.assertAlmostEqual(yaw_from_heading_vector(0.0, 1.0), np.pi / 2)
        self.assertAlmostEqual(yaw_from_heading_vector(-1.0, 0.0), np.pi)
        with self.assertRaises(ValueError):
            yaw_from_heading_vector(0.0, 0.0)

    def test_invalid_altitude_rejected(self):
        with self.assertRaises(ValueError):
            project_point((0.0, 0.0), Pose(0.0, 0.0, 0.0, 0.0), CAM)
        with self.assertRaises(ValueError):
            altitude_from_radius_px(0.0, 1.0, CAM)


if __name__ == "__main__":
    unittest.main()
