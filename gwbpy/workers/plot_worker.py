"""
gwbpy.workers.plot_worker

Runs inside the physics environment (which has matplotlib). Renders the two
images that gwbpy.plot_residuals() shows on a plane in Blender:

  background: opaque, with axes, labels, grid and a faint copy of the curve
  overlay:    transparent, with the bright curve and the dots

Both use the same figure size and axes rectangle, so they line up exactly.
"""

import argparse

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_W, FIG_H = 8.0, 3.0
BACKGROUND = "#0b0d14"
FOREGROUND = "#e8e8e8"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out-bg", required=True)
    p.add_argument("--out-ov", required=True)
    p.add_argument("--color", default="#66ccff")
    p.add_argument("--pulsar", type=int, default=0)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--ymax", type=float, required=True)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--dot-size", type=float, default=18.0)
    p.add_argument("--curve", type=int, default=1)
    p.add_argument("--rect", type=float, nargs=4, required=True)
    a = p.parse_args()

    d = np.load(a.data)
    dot_f, dot_d = d["dot_f"], d["dot_d"]
    cf, cd = d["curve_f"], d["curve_d"]
    d.close()
    xlim = (1.0, float(a.frames))
    ylim = (-a.ymax, a.ymax)

    # Background: opaque, with axes and labels.
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=a.dpi, facecolor=BACKGROUND)
    ax = fig.add_axes(a.rect, facecolor=BACKGROUND)
    for spine in ax.spines.values():
        spine.set_color(FOREGROUND)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=FOREGROUND, labelsize=9)
    ax.axhline(0.0, color=FOREGROUND, lw=0.6, alpha=0.5)
    ax.grid(True, color=FOREGROUND, alpha=0.08, lw=0.5)
    if a.curve:
        ax.plot(cf, cd, color=a.color, lw=1.2, alpha=0.35)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("arrival frame", color=FOREGROUND, fontsize=10)
    ax.set_ylabel("delay (frames, exaggerated)", color=FOREGROUND, fontsize=10)
    fig.text(0.5, 0.95, f"Pulsar {a.pulsar}: timing residuals (exaggerated)",
             color=FOREGROUND, fontsize=11, ha="center", va="top")
    fig.savefig(a.out_bg, dpi=a.dpi, facecolor=BACKGROUND)
    plt.close(fig)

    # Overlay: transparent, with the bright curve and the dots.
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=a.dpi)
    ax = fig.add_axes(a.rect)
    ax.set_axis_off()
    if a.curve:
        ax.plot(cf, cd, color=a.color, lw=1.6, alpha=0.9)
    ax.scatter(dot_f, dot_d, s=a.dot_size, color=a.color, edgecolors="white",
               linewidths=0.6, zorder=3, clip_on=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    fig.savefig(a.out_ov, dpi=a.dpi, transparent=True)
    plt.close(fig)

    # Check what was written.
    bg = plt.imread(a.out_bg)
    ov = plt.imread(a.out_ov)
    if bg.shape != ov.shape:
        raise SystemExit("The background and overlay images have different sizes.")
    if float(ov[..., 3].min()) > 0.01:
        raise SystemExit("The overlay has no transparent pixels.")
    if float(bg[..., 3].min()) < 0.99:
        raise SystemExit("The background is not opaque.")
    print(f"[worker] Rendered {bg.shape[1]}x{bg.shape[0]} px: {len(dot_f)} dots, "
          f"y range +-{a.ymax:.2f} frames.")


if __name__ == "__main__":
    main()
