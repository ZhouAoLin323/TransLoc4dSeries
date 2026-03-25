#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from transloc4d.datasets.ego_vel_estimate import estimate_ego_vel


def load_pc_paths_from_csv(csv_path: Path, max_items: int = 6):
    paths = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row["query_pc_path"]
            d = row["db_pc_path"]
            if Path(q).is_file():
                paths.append(Path(q))
            if len(paths) < max_items and Path(d).is_file():
                paths.append(Path(d))
            if len(paths) >= max_items:
                break
    if len(paths) == 0:
        raise RuntimeError(f"No valid pointcloud paths found in {csv_path}")
    return paths[:max_items]


def draw_pc(ax, arr, title, xlim=None, ylim=None):
    ax.scatter(arr[:, 0], arr[:, 1], s=0.7, c="k")
    ax.set_aspect("equal", adjustable="box")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)


def refined_pc(pc: np.ndarray):
    ok, _, refined = estimate_ego_vel(pc, retain_vel=False)
    if not ok or refined is None or len(refined) == 0:
        return pc
    return refined


def main():
    parser = argparse.ArgumentParser(description="Generate qualitative panel like TransLoc4D figure style.")
    parser.add_argument("--camera_images", nargs="+", required=True, help="6 camera image paths")
    parser.add_argument("--pairs_csv", default="docs/figures_doppler_new/retrieval_pairs_from_figure.csv")
    parser.add_argument("--out", default="docs/figures_doppler_new/figure_qualitative_style_like_transloc4d.png")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=3)
    args = parser.parse_args()

    n_items = args.rows * args.cols
    cam_paths = [Path(p) for p in args.camera_images]
    if len(cam_paths) < n_items:
        raise ValueError(f"Need at least {n_items} camera images, got {len(cam_paths)}")

    pc_paths = load_pc_paths_from_csv(Path(args.pairs_csv), max_items=n_items)

    fig = plt.figure(figsize=(12.8, 6.8), dpi=260, constrained_layout=True)
    outer = fig.add_gridspec(args.rows, args.cols, wspace=0.25, hspace=0.35)

    titles = [
        "Night Query", "Day Reference", "Rain Query",
        "Day Reference", "Night Query", "Day Reference",
    ]

    for idx in range(n_items):
        r = idx // args.cols
        c = idx % args.cols
        gs = outer[r, c].subgridspec(1, 3, wspace=0.05)

        cam_img = Image.open(cam_paths[idx]).convert("RGB")
        pc = np.load(pc_paths[idx]).astype(np.float32)
        rf = refined_pc(pc)

        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(cam_img)
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_title(titles[idx] if idx < len(titles) else f"Sample {idx+1}", fontsize=9)

        x_min, x_max = float(np.min(pc[:, 0])), float(np.max(pc[:, 0]))
        y_min, y_max = float(np.min(pc[:, 1])), float(np.max(pc[:, 1]))
        pad_x = max(1.0, 0.05 * (x_max - x_min))
        pad_y = max(1.0, 0.05 * (y_max - y_min))
        xlim = (x_min - pad_x, x_max + pad_x)
        ylim = (y_min - pad_y, y_max + pad_y)

        ax1 = fig.add_subplot(gs[0, 1])
        draw_pc(ax1, pc, "Original", xlim=xlim, ylim=ylim)

        ax2 = fig.add_subplot(gs[0, 2])
        keep_ratio = 100.0 * len(rf) / max(len(pc), 1)
        draw_pc(ax2, rf, f"Refined ({keep_ratio:.1f}%)", xlim=xlim, ylim=ylim)

    caption = (
        "Challenging query/reference examples. For each sample, the camera frame (left), original radar point cloud (middle), "
        "and refined radar point cloud (right) are shown."
    )
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=10)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
