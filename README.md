# Drone Landing-Pad Pose Estimator

Estimate a drone's relative pose — **x/y offset (m), altitude (m) and yaw (°)** — above a
landing pad from a single downward camera image. Everything is built from scratch in
pure NumPy: the synthetic scene renderer, the detector (thresholding + RANSAC circle
fit), and the pinhole pose recovery. No OpenCV, no scikit-learn, no pretrained models.

> **Honesty note:** all imagery in this repo is **synthetic**, rendered by the code
> itself. The metrics below measure the estimator on that controlled test-bed —
> they are *not* real-flight performance. See [Limitations](#limitations).

![Synthetic scenes with detection overlay](docs/images/sample_scenes.png)

## Results (500 random synthetic scenes, seed 20261213)

Scenes: altitude 2.5–9 m, horizontal offset up to 45% of altitude, yaw uniform in
(−180°, 180°], 35% clean / 65% occluded (target 5–35% of the pad disk covered by a
grey obstacle rectangle), Gaussian noise σ = 2–9 grey levels, 3×3 blur in 80% of
scenes, ±22% lighting gradient. Success = radial error ≤ 0.15 m **and** |yaw error|
≤ 10°, counted over *all* scenes (a missed detection is a failure, not skipped).
Full numbers: [`results/results.json`](results/results.json).

| Metric | **Proposed (RANSAC circle + arrow)** | Naive baseline (bright centroid, no yaw) |
|---|---|---|
| Success rate | **94.8%** | 2.2% |
| Detection rate | 96.8% (484/500) | 100% |
| MAE x | **0.012 m** | 1.145 m |
| MAE y | **0.011 m** | 1.099 m |
| MAE radial | **0.018 m** (p90: 0.040 m) | 1.768 m (p90: 3.736 m) |
| MAE altitude | **0.21%** (bias +0.01%) | 19.28% (bias +19.28%) |
| MAE yaw | **0.83°** (p90: 1.85°) | 91.14° (assumes yaw = 0) |

### Failure analysis — by occlusion (measured % of pad disk covered)

| Occlusion | n | Detection | Success | Radial MAE | Yaw MAE |
|---|---|---|---|---|---|
| none | 172 | 100% | **100%** | 0.007 m | 0.23° |
| light (<12%) | 82 | 98.8% | 98.8% | 0.012 m | 0.47° |
| medium (12–25%) | 139 | 97.8% | 95.0% | 0.020 m | 1.08° |
| heavy (>25%) | 107 | 88.8% | 83.2% | 0.040 m | 1.86° |

### By altitude

| Altitude | n | Success | Radial MAE | Yaw MAE |
|---|---|---|---|---|
| 2.5–4 m | 120 | 95.0% | 0.018 m | 1.10° |
| 4–6 m | 168 | 94.6% | 0.016 m | 0.82° |
| 6–9 m | 212 | 94.8% | 0.020 m | 0.68° |

Altitude barely matters — the pad shrinks with height, but so does the
metres-per-pixel scale, and the two effects roughly cancel. **Occlusion is the
dominant failure driver**: when the obstacle covers the red heading arrow, yaw is
unobservable and the estimator (correctly) returns no pose; when it eats most of
the disk boundary, the circle fit degrades. Clean scenes are essentially exact
(0.7 cm radial MAE), which validates the geometry end to end.

![Error vs altitude](docs/images/error_vs_altitude.png)
![Error distributions vs baseline](docs/images/error_histograms.png)

## How it works

**The pad** (radius 1.0 m): concentric black/white rings, a red asymmetric heading
arrow along pad +X (breaks rotational symmetry so yaw is observable), and four blue
corner markers. Ground is a mid-grey chequer texture.

**Renderer** (`padpose/scene.py`): every pixel is back-projected through the pinhole
model (256×256, f = 200 px) onto the ground plane; colour is decided by pad-frame
coordinates. Then: lighting gradient → occluding rectangle → box blur → sensor noise.

**Detector** (`padpose/detector.py`):
1. Two-sided threshold — pad pixels are near-white, near-black, or red-dominant;
   the mid-grey ground is none of those (blue corners are excluded by design).
2. Outer boundary points of the mask.
3. **RANSAC circle fit** (250 samples, 2 px inlier band) + algebraic (Kasa) refit
   on inliers, with a documented +0.5 px edge correction. This is the key step:
   a centroid is dragged toward the visible part under occlusion/clipping, a
   circle fit is not — see the clipped, 32%-occluded panel in the figure above.
4. Heading = centroid of red pixels relative to the fitted centre.

**Pose recovery** (`padpose/geometry.py`, `padpose/pose.py`): with yaw ψ defined as
the angle of the camera's image-right axis from world +X, the pad +X axis points
along (cos ψ, sin ψ) in image coordinates, so ψ = atan2 of the arrow vector.
Altitude comes from apparent size, h = f·R / r_px; the centre offset is rotated
into the world frame and negated to give the drone's (x, y).

**Baseline**: centroid of bright pixels, altitude from bright-pixel area, yaw
assumed 0. It detects everything and gets almost nothing right — mainly because
without yaw, the x/y offset is rotated by the unknown heading, and because the
arrow/occluder eat bright area, biasing altitude by +19%.

## Quick start

```bash
pip install -r requirements.txt        # numpy + matplotlib only
python3 scripts/reproduce.py           # 500 scenes -> results/results.json + figures
python3 -m unittest discover -s tests  # 33 tests
```

```python
import numpy as np
from padpose import Camera, PadConfig, sample_params, render_scene, detect_pad, estimate_pose

rng = np.random.default_rng(0)
camera, pad = Camera(), PadConfig()
params = sample_params(rng)
image, truth = render_scene(params, camera, pad, rng)   # synthetic image + ground truth
estimate = estimate_pose(detect_pad(image, rng), camera, pad)
print("truth:   ", truth)
print("estimate:", estimate)
```

## Project structure

```
padpose/
  geometry.py    pinhole camera, projection/back-projection, pose recovery math
  scene.py       synthetic renderer: pad pattern, occlusion, blur, noise, lighting
  detector.py    threshold mask, boundary extraction, RANSAC + Kasa circle fit, baseline
  pose.py        detection -> pose (proposed + baseline)
  metrics.py     per-scene errors, aggregation, breakdowns
  experiment.py  Monte-Carlo evaluation over random scenes
  viz.py         the three figures in docs/images/
scripts/reproduce.py   regenerates results/results.json and all figures
tests/                 33 unittest tests (geometry, rendering, detector, metrics)
results/results.json   real output of the 500-scene run reported above
```

## Limitations

- **Synthetic only.** Real pads have worn paint, shadows, specular glare, grass/
  concrete textures and motion blur; none of that is modelled beyond a grey
  occluder, a lighting gradient, blur and Gaussian noise.
- **Nadir camera only** — no roll/pitch/tilt. A tilted camera turns the pad into
  an ellipse and needs a homography/PnP formulation instead of a circle fit.
- **Known pad radius and focal length** are assumed (standard for fiducial-style
  landing, but they must be calibrated in practice).
- The threshold assumes mid-grey ground and a colour-coded arrow; a real system
  would want adaptive thresholding or learned detection, plus temporal filtering
  (e.g. a Kalman filter) across frames — this is a single-frame estimator.
- Yaw is unobservable if the arrow is fully occluded; the estimator returns
  `None` rather than guessing.

## License

MIT — see [LICENSE](LICENSE).
