#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

from transloc4d.datasets.ego_vel_estimate import estimate_ego_vel


def parse_image_meta(img_path: Path):
    stem = img_path.stem
    m = re.search(r"smoke_2022-05-21_(\d)_(\d+)$", stem)
    if m is None:
        raise ValueError(f"Cannot parse bag id + timestamp from {img_path.name}")
    return int(m.group(1)), int(m.group(2))


def collect_nearest_raws(bag_path: Path, topic: str, target_ts_list):
    target_ts = np.asarray(target_ts_list, dtype=np.int64)
    best_dt = np.full(len(target_ts), np.iinfo(np.int64).max, dtype=np.int64)
    best_raw = [None] * len(target_ts)
    best_conn = [None] * len(target_ts)

    with Reader(str(bag_path)) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if len(conns) == 0:
            raise RuntimeError(f"Topic {topic} not found in {bag_path}")

        for conn, t, raw in reader.messages(connections=conns):
            dt = np.abs(target_ts - np.int64(t))
            better = dt < best_dt
            if np.any(better):
                idxs = np.where(better)[0]
                for i in idxs:
                    best_dt[i] = dt[i]
                    best_raw[i] = raw
                    best_conn[i] = conn

    if any(x is None for x in best_raw):
        raise RuntimeError(f"Failed to find nearest radar messages in {bag_path}")

    return best_conn, best_raw, best_dt


def pointcloud_msg_to_numpy(msg):
    points = msg.points
    channels = {ch.name: np.asarray(ch.values, dtype=np.float32) for ch in msg.channels}

    n = len(points)
    xyz = np.empty((n, 3), dtype=np.float32)
    xyz[:, 0] = [p.x for p in points]
    xyz[:, 1] = [p.y for p in points]
    xyz[:, 2] = [p.z for p in points]

    doppler = channels.get("Doppler", np.zeros((n,), dtype=np.float32))
    power = channels.get("Power", np.ones((n,), dtype=np.float32))

    arr = np.empty((n, 5), dtype=np.float32)
    arr[:, :3] = xyz
    arr[:, 3] = doppler
    arr[:, 4] = power
    return arr


def fallback_static_subset(pc: np.ndarray, min_keep_ratio: float):
    abs_v = np.abs(pc[:, 3]) if pc.shape[1] >= 4 else np.zeros((len(pc),), dtype=np.float32)
    keep_n = max(1, min(len(pc), int(np.ceil(len(pc) * min_keep_ratio))))
    idx = np.argpartition(abs_v, keep_n - 1)[:keep_n]
    return pc[idx]


def refine_pc(pc: np.ndarray, min_keep_ratio: float):
    ok, _, refined = estimate_ego_vel(pc, retain_vel=False)
    if not ok or refined is None or len(refined) == 0:
        return fallback_static_subset(pc, min_keep_ratio)
    ratio = len(refined) / max(len(pc), 1)
    if ratio < min_keep_ratio:
        return fallback_static_subset(pc, min_keep_ratio)
    return refined


def draw_pc(ax, pc: np.ndarray, mode: str, xlim, ylim, title: str):
    if mode == "doppler":
        d = pc[:, 3]
        c = np.zeros((pc.shape[0], 3), dtype=np.float32)
        c[d > 0.15] = np.array([1.0, 0.2, 0.2])
        c[d < -0.15] = np.array([0.2, 0.2, 1.0])
        c[(d >= -0.15) & (d <= 0.15)] = np.array([0.08, 0.08, 0.08])
        ax.scatter(pc[:, 0], pc[:, 1], s=0.9, c=c)
    else:
        ax.scatter(pc[:, 0], pc[:, 1], s=0.9, c="black")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8, pad=2)


def draw_spectrum(ax, pc: np.ndarray, title: str):
    d = pc[:, 3] if pc.shape[1] >= 4 else np.zeros((len(pc),), dtype=np.float32)
    bins = np.linspace(-3.0, 3.0, 41)
    hist, edges = np.histogram(d, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.fill_between(centers, hist, color="#7b4ab3", alpha=0.35)
    ax.plot(centers, hist, color="#5b2a86", linewidth=1.2)
    ax.axvline(0.0, color="#777", linestyle="--", linewidth=0.8)

    moving_ratio = float(np.mean(np.abs(d) > 0.15) * 100.0) if len(d) else 0.0
    ax.text(0.03, 0.90, f"|v|>0.15: {moving_ratio:.1f}%", transform=ax.transAxes, fontsize=7)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8, pad=2)


def main():
    parser = argparse.ArgumentParser(description="Method-featured qualitative panel: RGB + Original + FSE Spectrum + Refined.")
    parser.add_argument("--rgb_dir", default="docs/new_picture/smoke_cp_selected8_v2")
    parser.add_argument("--topic", default="/radar_enhanced_pcl")
    parser.add_argument("--min_keep_ratio", type=float, default=0.80)
    parser.add_argument(
        "--group_titles",
        default="Daytime Seq-A,Daytime Seq-B,Smoky Seq-A,Daytime Seq-C",
    )
    parser.add_argument("--out", default="docs/figures_doppler_new/figure_method_featured_fse_gdff.png")
    args = parser.parse_args()

    rgb_files = sorted(Path(args.rgb_dir).glob("*.jpg"))
    if len(rgb_files) < 8:
        raise RuntimeError(f"Need at least 8 RGB images in {args.rgb_dir}, found {len(rgb_files)}")
    rgb_files = rgb_files[:8]

    metas = [parse_image_meta(p) for p in rgb_files]

    bag_root = Path("/root/autodl-tmp/TransLoc4D-main/TransLoc4D/smoke_cp")
    bag_map = {
        0: bag_root / "smoke_2022-05-21_0.bag",
        1: bag_root / "smoke_2022-05-21_1.bag",
    }

    typestore = get_typestore(Stores.ROS1_NOETIC)
    targets_by_bag = {0: [], 1: []}
    idx_by_bag = {0: [], 1: []}
    for i, (bag_id, ts) in enumerate(metas):
        targets_by_bag[bag_id].append(ts)
        idx_by_bag[bag_id].append(i)

    pcs = [None] * len(rgb_files)
    dts_ns = [None] * len(rgb_files)
    for bag_id in [0, 1]:
        if len(targets_by_bag[bag_id]) == 0:
            continue
        conns, raws, dts = collect_nearest_raws(bag_map[bag_id], args.topic, targets_by_bag[bag_id])
        for local_i, global_i in enumerate(idx_by_bag[bag_id]):
            msg = typestore.deserialize_ros1(raws[local_i], conns[local_i].msgtype)
            pcs[global_i] = pointcloud_msg_to_numpy(msg)
            dts_ns[global_i] = int(dts[local_i])

    if any(p is None for p in pcs):
        raise RuntimeError("Failed to sync point clouds for all images.")

    titles = [x.strip() for x in args.group_titles.split(",")]
    if len(titles) != 4:
        raise RuntimeError("--group_titles must have 4 comma-separated titles")

    fig = plt.figure(figsize=(20.5, 6.2), dpi=280)
    gs = fig.add_gridspec(2, 16, wspace=0.03, hspace=0.05)

    centers = []
    for gi in range(4):
        top_i, bot_i = gi * 2, gi * 2 + 1
        top_pc, bot_pc = pcs[top_i], pcs[bot_i]
        top_rf = refine_pc(top_pc, args.min_keep_ratio)
        bot_rf = refine_pc(bot_pc, args.min_keep_ratio)

        x_min = min(float(np.min(top_pc[:, 0])), float(np.min(bot_pc[:, 0])))
        x_max = max(float(np.max(top_pc[:, 0])), float(np.max(bot_pc[:, 0])))
        y_min = min(float(np.min(top_pc[:, 1])), float(np.min(bot_pc[:, 1])))
        y_max = max(float(np.max(top_pc[:, 1])), float(np.max(bot_pc[:, 1])))
        pad_x = max(1.0, 0.05 * (x_max - x_min))
        pad_y = max(1.0, 0.05 * (y_max - y_min))
        xlim = (x_min - pad_x, x_max + pad_x)
        ylim = (y_min - pad_y, y_max + pad_y)

        c0 = gi * 4
        c1 = c0 + 1
        c2 = c0 + 2
        c3 = c0 + 3

        ax_img_t = fig.add_subplot(gs[0, c0])
        ax_img_t.imshow(Image.open(rgb_files[top_i]).convert("RGB"))
        ax_img_t.set_xticks([])
        ax_img_t.set_yticks([])

        ax_org_t = fig.add_subplot(gs[0, c1])
        draw_pc(ax_org_t, top_pc, "black", xlim, ylim, "Original")

        ax_spec_t = fig.add_subplot(gs[0, c2])
        draw_spectrum(ax_spec_t, top_pc, "FSE Spectrum")

        ax_ref_t = fig.add_subplot(gs[0, c3])
        draw_pc(ax_ref_t, top_rf, "black", xlim, ylim, "Refined")

        ax_img_b = fig.add_subplot(gs[1, c0])
        ax_img_b.imshow(Image.open(rgb_files[bot_i]).convert("RGB"))
        ax_img_b.set_xticks([])
        ax_img_b.set_yticks([])

        ax_org_b = fig.add_subplot(gs[1, c1])
        draw_pc(ax_org_b, bot_pc, "black", xlim, ylim, "Original")

        ax_spec_b = fig.add_subplot(gs[1, c2])
        draw_spectrum(ax_spec_b, bot_pc, "FSE Spectrum")

        ax_ref_b = fig.add_subplot(gs[1, c3])
        draw_pc(ax_ref_b, bot_rf, "black", xlim, ylim, "Refined")

        dt_top_ms = dts_ns[top_i] / 1e6
        dt_bot_ms = dts_ns[bot_i] / 1e6
        bb_l = ax_img_t.get_position()
        bb_r = ax_ref_t.get_position()
        cx = (bb_l.x0 + bb_r.x1) * 0.5
        centers.append((cx, dt_top_ms, dt_bot_ms))

    for i, (cx, dt_t, dt_b) in enumerate(centers):
        fig.text(
            cx,
            0.938,
            f"{titles[i]} (Δt: {dt_t:.1f}/{dt_b:.1f} ms)",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="semibold",
        )

    caption = (
        "Method-featured qualitative visualization. Each sample shows RGB, original radar cloud, "
        "FSE Doppler-spectrum cue, and refined cloud after motion-consistent filtering, highlighting spectral prior usage."
    )
    fig.text(0.5, 0.018, caption, ha="center", va="bottom", fontsize=10)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
