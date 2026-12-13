"""Error metrics and aggregation for pose estimates."""
from __future__ import annotations

import numpy as np

from .geometry import Pose, wrap_angle

SUCCESS_RADIAL_M = 0.15
SUCCESS_YAW_DEG = 10.0


def pose_errors(truth: Pose, estimate: Pose | None) -> dict:
    """Per-scene errors. A missing estimate is a failure, not a zero."""
    if estimate is None:
        return {"detected": False}
    dx = estimate.x - truth.x
    dy = estimate.y - truth.y
    return {
        "detected": True,
        "dx": float(dx),
        "dy": float(dy),
        "radial_m": float(np.hypot(dx, dy)),
        "altitude_err_m": float(estimate.altitude - truth.altitude),
        "altitude_err_pct": float(
            100.0 * (estimate.altitude - truth.altitude) / truth.altitude),
        "yaw_err_deg": float(np.degrees(wrap_angle(estimate.yaw - truth.yaw))),
    }


def is_success(err: dict) -> bool:
    return bool(err.get("detected")
                and err["radial_m"] <= SUCCESS_RADIAL_M
                and abs(err["yaw_err_deg"]) <= SUCCESS_YAW_DEG)


def aggregate(errors: list[dict]) -> dict:
    """Aggregate a list of per-scene error dicts into headline metrics.

    MAEs are over detected scenes; the success rate is over ALL scenes, so
    a method cannot look good by only answering the easy ones.
    """
    n = len(errors)
    det = [e for e in errors if e.get("detected")]
    out = {
        "n_scenes": n,
        "n_detected": len(det),
        "detection_rate": round(len(det) / n, 4) if n else 0.0,
        "success_rate": round(sum(is_success(e) for e in errors) / n, 4) if n else 0.0,
        "success_criterion": f"radial <= {SUCCESS_RADIAL_M} m and |yaw| <= {SUCCESS_YAW_DEG} deg",
    }
    if det:
        out.update({
            "mae_x_m": round(float(np.mean([abs(e["dx"]) for e in det])), 4),
            "mae_y_m": round(float(np.mean([abs(e["dy"]) for e in det])), 4),
            "mae_radial_m": round(float(np.mean([e["radial_m"] for e in det])), 4),
            "p90_radial_m": round(float(np.percentile([e["radial_m"] for e in det], 90)), 4),
            "mae_altitude_pct": round(
                float(np.mean([abs(e["altitude_err_pct"]) for e in det])), 3),
            "bias_altitude_pct": round(
                float(np.mean([e["altitude_err_pct"] for e in det])), 3),
            "mae_yaw_deg": round(
                float(np.mean([abs(e["yaw_err_deg"]) for e in det])), 3),
            "p90_yaw_deg": round(
                float(np.percentile([abs(e["yaw_err_deg"]) for e in det], 90)), 3),
        })
    return out


def breakdown(records: list[dict], key: str, bins: list[tuple]) -> list[dict]:
    """Success rate / radial MAE grouped by bins of a record field.

    ``records`` items must carry ``key`` plus an ``error`` dict; ``bins`` is a
    list of (lo, hi, label).
    """
    rows = []
    for lo, hi, label in bins:
        subset = [r for r in records if lo <= r[key] < hi]
        if not subset:
            rows.append({"bin": label, "n": 0})
            continue
        agg = aggregate([r["error"] for r in subset])
        rows.append({
            "bin": label, "n": len(subset),
            "detection_rate": agg["detection_rate"],
            "success_rate": agg["success_rate"],
            "mae_radial_m": agg.get("mae_radial_m"),
            "mae_yaw_deg": agg.get("mae_yaw_deg"),
        })
    return rows
