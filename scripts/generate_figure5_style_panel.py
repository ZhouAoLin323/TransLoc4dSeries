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


def load_pairs(csv_path: Path, groups: int = 4):
    pairs = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = Path(row["query_pc_path"])
            d = Path(row["db_pc_path"])
            if q.is_file() and d.is_file():
                pairs.append((q, d))
            if len(pairs) >= groups:
                break
    if len(pairs) < groups:
        raise RuntimeError(f"Need {groups} valid query/db pairs, only found {len(pairs)}")
    return pairs


def draw_pc(
    ax,
    pc: np.ndarray,
    title: str,
    xlim=None,
    ylim=None,
    mode: str = "black",
    show_title: bool = True,
    point_size: float = 0.8,
):
    if mode == "doppler" and pc.shape[1] >= 4:
        d = pc[:, 3]
        c = np.zeros((pc.shape[0], 3), dtype=np.float32)
        c[d > 0.15] = np.array([1.0, 0.2, 0.2])
        c[d < -0.15] = np.array([0.2, 0.2, 1.0])
        c[(d >= -0.15) & (d <= 0.15)] = np.array([0.05, 0.05, 0.05])
        ax.scatter(pc[:, 0], pc[:, 1], s=point_size, c=c)
    else:
        ax.scatter(pc[:, 0], pc[:, 1], s=point_size, c="black")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if show_title:
        ax.set_title(title, fontsize=8, pad=2)


def _fallback_static_subset(pc: np.ndarray, min_keep_ratio: float):
    if pc.shape[1] < 4:
        keep_n = int(np.ceil(len(pc) * min_keep_ratio))
        keep_n = max(1, min(keep_n, len(pc)))
        return pc[:keep_n]

    abs_v = np.abs(pc[:, 3])
    keep_n = int(np.ceil(len(pc) * min_keep_ratio))
    keep_n = max(1, min(keep_n, len(pc)))
    idx = np.argpartition(abs_v, keep_n - 1)[:keep_n]
    return pc[idx]


def refine_pc(pc: np.ndarray, min_keep_ratio: float = 0.30):
    ok, _, refined = estimate_ego_vel(pc, retain_vel=False)
    if not ok or refined is None or len(refined) == 0:
        return _fallback_static_subset(pc, min_keep_ratio)

    keep_ratio = len(refined) / max(len(pc), 1)
    if keep_ratio < min_keep_ratio:
        return _fallback_static_subset(pc, min_keep_ratio)
    return refined


def main():
    parser = argparse.ArgumentParser(description="Generate Figure-5-style qualitative panel (RGB + Original + Refined).")
    parser.add_argument("--pairs_csv", default="docs/figures_doppler_new/retrieval_pairs_from_figure.csv")
    parser.add_argument("--rgb_dir", default="docs/new_picture/smoke_cp_rgb_samples")
    parser.add_argument("--out", default="docs/figures_doppler_new/figure5_style_panel.png")
    parser.add_argument(
        "--group_titles",
        default="Nighttime Query Frames,Daytime Reference Frames,Rainy Query Frames,Daytime Reference Frames",
    )
    parser.add_argument("--minimal", action="store_true", help="Minimal publication mode: remove per-subplot titles.")
    parser.add_argument("--min_keep_ratio", type=float, default=0.30, help="Minimum kept-point ratio for refined visualization.")
    parser.add_argument("--point_size", type=float, default=0.85, help="Point size for point cloud scatter plots.")
    parser.add_argument("--orig_mode", choices=["doppler", "black"], default="doppler", help="Color mode for original point clouds.")
    args = parser.parse_args()

    groups = 4
    pairs = load_pairs(Path(args.pairs_csv), groups=groups)

    rgb_files = sorted(Path(args.rgb_dir).glob("*.jpg"))
    if len(rgb_files) < groups * 2:
        raise RuntimeError(f"Need at least {groups * 2} RGB frames in {args.rgb_dir}, found {len(rgb_files)}")

    group_titles = [x.strip() for x in args.group_titles.split(",")]
    if len(group_titles) != groups:
        raise RuntimeError("--group_titles must contain exactly 4 comma-separated titles")

    fig = plt.figure(figsize=(16.5, 5.8), dpi=280)
    gs = fig.add_gridspec(2, groups * 3, wspace=0.03, hspace=0.05)

    # collect x-centers for group titles
    centers = []

    for gi in range(groups):
        q_path, d_path = pairs[gi]
        q_pc = np.load(q_path).astype(np.float32)
        d_pc = np.load(d_path).astype(np.float32)

        q_rf = refine_pc(q_pc, min_keep_ratio=args.min_keep_ratio)
        d_rf = refine_pc(d_pc, min_keep_ratio=args.min_keep_ratio)

        x_min = min(float(np.min(q_pc[:, 0])), float(np.min(d_pc[:, 0])))
        x_max = max(float(np.max(q_pc[:, 0])), float(np.max(d_pc[:, 0])))
        y_min = min(float(np.min(q_pc[:, 1])), float(np.min(d_pc[:, 1])))
        y_max = max(float(np.max(q_pc[:, 1])), float(np.max(d_pc[:, 1])))
        pad_x = max(1.0, 0.05 * (x_max - x_min))
        pad_y = max(1.0, 0.05 * (y_max - y_min))
        xlim = (x_min - pad_x, x_max + pad_x)
        ylim = (y_min - pad_y, y_max + pad_y)

        c0 = gi * 3
        c1 = c0 + 1
        c2 = c0 + 2

        # top row (query-like)
        ax_img_t = fig.add_subplot(gs[0, c0])
        ax_img_t.imshow(Image.open(rgb_files[gi * 2]).convert("RGB"))
        ax_img_t.set_xticks([])
        ax_img_t.set_yticks([])
        if args.minimal:
            for sp in ax_img_t.spines.values():
                sp.set_visible(False)

        ax_org_t = fig.add_subplot(gs[0, c1])
        draw_pc(
            ax_org_t,
            q_pc,
            "Original" if args.orig_mode == "black" else "Original (Doppler)",
            xlim=xlim,
            ylim=ylim,
            mode=args.orig_mode,
            show_title=not args.minimal,
            point_size=args.point_size,
        )

        ax_ref_t = fig.add_subplot(gs[0, c2])
        keep_q = 100.0 * len(q_rf) / max(len(q_pc), 1)
        draw_pc(
            ax_ref_t,
            q_rf,
            f"Refined ({keep_q:.1f}%)",
            xlim=xlim,
            ylim=ylim,
            mode="black",
            show_title=not args.minimal,
            point_size=args.point_size,
        )

        # bottom row (reference-like)
        ax_img_b = fig.add_subplot(gs[1, c0])
        ax_img_b.imshow(Image.open(rgb_files[gi * 2 + 1]).convert("RGB"))
        ax_img_b.set_xticks([])
        ax_img_b.set_yticks([])
        if args.minimal:
            for sp in ax_img_b.spines.values():
                sp.set_visible(False)

        ax_org_b = fig.add_subplot(gs[1, c1])
        draw_pc(
            ax_org_b,
            d_pc,
            "Original" if args.orig_mode == "black" else "Original (Doppler)",
            xlim=xlim,
            ylim=ylim,
            mode=args.orig_mode,
            show_title=not args.minimal,
            point_size=args.point_size,
        )

        ax_ref_b = fig.add_subplot(gs[1, c2])
        keep_d = 100.0 * len(d_rf) / max(len(d_pc), 1)
        draw_pc(
            ax_ref_b,
            d_rf,
            f"Refined ({keep_d:.1f}%)",
            xlim=xlim,
            ylim=ylim,
            mode="black",
            show_title=not args.minimal,
            point_size=args.point_size,
        )

        bb_l = ax_img_t.get_position()
        bb_r = ax_ref_t.get_position()
        centers.append((bb_l.x0 + bb_r.x1) * 0.5)

    for i, cx in enumerate(centers):
        fig.text(cx, 0.935, group_titles[i], ha="center", va="center", fontsize=11, fontweight="semibold")

    if args.orig_mode == "doppler":
        caption = (
            "Figure 5-style qualitative examples with motion cues. "
            "Original point clouds are Doppler-colored to highlight dynamic/noisy targets, while refined clouds show static-structure-preserving suppression (FSE+GDFF effect)."
        )
    else:
        caption = (
            "Figure 5-style qualitative examples. "
            "For each sub-group, RGB image (left), original radar point cloud (middle), and refined radar point cloud (right) are shown."
        )
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=10)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
