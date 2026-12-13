"""Drone landing-pad pose estimation from synthetic downward imagery.

Pure NumPy: scene rendering, RANSAC circle detection, pinhole pose recovery
and Monte-Carlo evaluation. All imagery is synthetic and labelled as such.
"""
from .geometry import Camera, Pose
from .scene import PadConfig, SceneParams, render_scene, sample_params
from .detector import Detection, detect_pad
from .pose import estimate_pose, estimate_pose_baseline
from .experiment import run_experiment

__all__ = [
    "Camera", "Pose", "PadConfig", "SceneParams", "render_scene",
    "sample_params", "Detection", "detect_pad", "estimate_pose",
    "estimate_pose_baseline", "run_experiment",
]
__version__ = "1.0.0"
