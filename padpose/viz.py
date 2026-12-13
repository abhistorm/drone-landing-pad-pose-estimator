"""Plots generated from actual run data (matplotlib, Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from .detector import detect_pad
from .geometry import Camera, Pose, project_point
from .scene import PadConfig, SceneParams, render_scene


def sample_scenes_figure(path: Path, seed: int = 7) -> None:
    """Six rendered scenes (varied pose/occlusion) with detection overlay:
    fitted circle + centre (cyan), true centre (yellow cross), heading
    arrow centroid (magenta dot)."""
    camera, pad = Camera(), PadConfig()
    rng = np.random.default_rng(seed)
    cases = [
        SceneParams(Pose(0.0, 0.0, 4.0, 0.3)),
        SceneParams(Pose(0.9, -0.6, 3.2, 2.1)),
        SceneParams(Pose(-1.4, 1.1, 6.0, -1.2), occlusion=0.18),
        SceneParams(Pose(0.4, 0.8, 8.5, 0.9)),
        SceneParams(Pose(-0.7, -0.9, 2.8, -2.6), occlusion=0.30),
        SceneParams(Pose(1.8, 0.5, 5.0, 1.7), occlusion=0.10),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    for ax, params in zip(axes.ravel(), cases):
        params.noise_sigma = 5.0
        params.light_gx, params.light_gy = 0.15, -0.1
        image, truth = render_scene(params, camera, pad, rng)
        det = detect_pad(image, rng)
        ax.imshow(image)
        tu, tv = project_point((0.0, 0.0), params.pose, camera)
        ax.plot(tu, tv, "x", color="yellow", ms=11, mew=2, label="true centre")
        if det is not None:
            ax.add_patch(Circle(det.centre_uv, det.radius_px, fill=False,
                                color="cyan", lw=1.8, label="fitted circle"))
            ax.plot(*det.centre_uv, "+", color="cyan", ms=12, mew=2)
            if det.heading_uv is not None:
                ax.plot(*det.heading_uv, "o", color="magenta", ms=6,
                        label="arrow centroid")
        ax.set_title(f"h={truth['altitude']:.1f} m, yaw={np.degrees(truth['yaw']):.0f}°, "
                     f"occl={truth['occlusion_measured']*100:.0f}%", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    axes.ravel()[0].legend(loc="lower left", fontsize=8, framealpha=0.85)
    fig.suptitle("Synthetic downward scenes with detection overlay", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def error_vs_altitude_figure(records: list[dict], path: Path) -> None:
    """Radial + yaw error vs altitude (detected scenes), coloured by
    measured occlusion, with success thresholds."""
    det = [r for r in records if r["error"].get("detected")]
    alt = np.array([r["altitude"] for r in det])
    radial = np.array([r["error"]["radial_m"] for r in det])
    yaw = np.array([abs(r["error"]["yaw_err_deg"]) for r in det])
    occl = np.array([r["occlusion_measured"] for r in det]) * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    for ax, vals, thresh, ylabel, title in [
        (axes[0], radial, 0.15, "radial position error (m)", "Position error vs altitude"),
        (axes[1], yaw, 10.0, "|yaw error| (deg)", "Yaw error vs altitude"),
    ]:
        sc = ax.scatter(alt, vals, c=occl, cmap="viridis", s=14, alpha=0.75)
        ax.axhline(thresh, color="crimson", ls="--", lw=1.2,
                   label=f"success threshold ({thresh})")
        # Median in altitude bins.
        bins = np.linspace(2.5, 9.0, 8)
        centres, medians = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (alt >= lo) & (alt < hi)
            if m.sum() >= 5:
                centres.append((lo + hi) / 2)
                medians.append(np.median(vals[m]))
        ax.plot(centres, medians, color="black", lw=2, marker="o",
                label="median per bin")
        ax.set_xlabel("altitude (m)"); ax.set_ylabel(ylabel)
        ax.set_title(title); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        ax.set_ylim(bottom=0)
    fig.colorbar(sc, ax=axes, label="occluded pad area (%)", shrink=0.9)
    fig.suptitle("Estimator error vs altitude (synthetic scenes)", fontsize=12)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def error_histograms_figure(records: list[dict], baseline_records: list[dict],
                            path: Path) -> None:
    """Radial-error and yaw-error histograms: proposed vs naive baseline."""
    def vals(recs, key, absolute=True):
        out = [r["error"][key] for r in recs if r["error"].get("detected")]
        return np.abs(out) if absolute else np.array(out)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    panels = [
        (axes[0], vals(records, "radial_m"), vals(baseline_records, "radial_m"),
         "radial position error (m)", "Position error", 0.15, 1.2),
        (axes[1], vals(records, "yaw_err_deg"), vals(baseline_records, "yaw_err_deg"),
         "|yaw error| (deg)", "Yaw error (baseline assumes yaw = 0)", 10.0, 180.0),
        (axes[2], vals(records, "altitude_err_pct"),
         vals(baseline_records, "altitude_err_pct"),
         "|altitude error| (%)", "Altitude error", None, 60.0),
    ]
    for ax, prop, base, xlabel, title, thresh, xmax in panels:
        bins = np.linspace(0, xmax, 31)
        ax.hist(np.clip(base, 0, xmax), bins=bins, alpha=0.55,
                label="naive baseline", color="tab:orange")
        ax.hist(np.clip(prop, 0, xmax), bins=bins, alpha=0.75,
                label="RANSAC circle (proposed)", color="tab:blue")
        if thresh is not None:
            ax.axvline(thresh, color="crimson", ls="--", lw=1.2,
                       label="success threshold")
        ax.set_xlabel(xlabel); ax.set_ylabel("scenes"); ax.set_title(title)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Error distributions over all synthetic scenes", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
