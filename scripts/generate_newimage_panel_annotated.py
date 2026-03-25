#!/usr/bin/env python3
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_mapping(mapping_csv: Path):
    data = {}
    with open(mapping_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data[row["image"]] = row
    return data


def main():
    ws = Path("/root/autodl-tmp/TransLoc4D-main")
    image_dir = ws / "docs/newImage"
    mapping_csv = ws / "docs/figures_doppler_new/newImage_pc_spectrum/mapping.csv"
    out_path = ws / "docs/figures_doppler_new/newImage_panel_annotated.png"

    # Default 4 selected samples (can be changed quickly here)
    samples = [
        ("loop1", "002_1654229687114129257.jpg"),
        ("loop2", "005_1654229486621543957.jpg"),
        ("loop3", "004_1654233517975166270.jpg"),
        ("garden", "garden_2022-05-13_0__001_1652439598677255922.jpg"),
    ]

    mapping = load_mapping(mapping_csv)

    fig, axes = plt.subplots(3, 4, figsize=(16, 8), dpi=240)
    plt.subplots_adjust(wspace=0.35, hspace=0.5, bottom=0.16)

    for c, (label, image_name) in enumerate(samples):
        if image_name not in mapping:
            raise RuntimeError(f"{image_name} not found in mapping file")

        row = mapping[image_name]
        delta_us = int(row[" delta_us"] if " delta_us" in row else row["delta_us"])
        pc_path = Path(row[" pointcloud_path"] if " pointcloud_path" in row else row["pointcloud_path"])

        rgb = Image.open(image_dir / image_name).convert("RGB")
        pc = np.load(pc_path).astype(np.float32)

        # Row 1: RGB + Δt in title
        ax0 = axes[0, c]
        ax0.imshow(rgb)
        ax0.set_title(f"{label}  (Δt: {delta_us} us)", fontsize=11)
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Row 2: side view X-Z, color=Reflectivity(power)
        ax1 = axes[1, c]
        x = pc[:, 0]
        z = pc[:, 2]
        refl = pc[:, 4] if pc.shape[1] >= 5 else np.zeros((pc.shape[0],), dtype=np.float32)
        sc = ax1.scatter(x, z, c=refl, s=1.1, cmap="plasma", alpha=0.9)
        ax1.set_title("Unprocessed Point Cloud (Side View)", fontsize=8)
        ax1.set_xlabel("X (m): forward distance", fontsize=8)
        ax1.set_ylabel("Z (m): height", fontsize=8)
        ax1.tick_params(labelsize=7)
        cb = fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.02)
        cb.set_label("Reflectivity (a.u.)", fontsize=7)
        cb.ax.tick_params(labelsize=6)

        # Row 3: Doppler spectrum
        ax2 = axes[2, c]
        v = pc[:, 3] if pc.shape[1] >= 4 else np.zeros((pc.shape[0],), dtype=np.float32)
        v_min, v_max = -3.0, 3.0
        bins = 61
        hist, edges = np.histogram(v, bins=bins, range=(v_min, v_max), density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax2.fill_between(centers, hist, color="#8a5bc2", alpha=0.35)
        ax2.plot(centers, hist, color="#6a3ea8", linewidth=1.2)
        ax2.axvline(0.0, color="#777", linestyle="--", linewidth=0.8)

        thr = 0.15
        moving_ratio = float(np.mean(np.abs(v) > thr) * 100.0) if len(v) else 0.0
        ax2.text(0.02, 0.92, f"|v|>{thr:.2f}: {moving_ratio:.1f}%", transform=ax2.transAxes, fontsize=7)
        ax2.set_title("Doppler Spectrum", fontsize=8)
        ax2.set_xlabel("Radial velocity", fontsize=8)
        ax2.set_ylabel("Density", fontsize=8)
        ax2.tick_params(labelsize=7)
        ax2.text(
            0.5,
            -0.33,
            f"v_range=[{v_min:.1f},{v_max:.1f}], bins={bins}, normalization=density",
            transform=ax2.transAxes,
            ha="center",
            va="top",
            fontsize=7,
        )

    fig.text(
        0.5,
        0.04,
        "Row-2: unprocessed point cloud side view (X-Z) colored by reflectivity. "
        "Row-3: Doppler spectrum computed from the same matched frame.",
        ha="center",
        fontsize=10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
