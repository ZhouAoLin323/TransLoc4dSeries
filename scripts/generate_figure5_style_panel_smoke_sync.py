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
    # Expected pattern: 01_night_q_smoke_2022-05-21_1_<timestamp>.jpg
    stem = img_path.stem
    m = re.search(r"smoke_2022-05-21_(\d)_(\d+)$", stem)
    if m is None:
        raise ValueError(f"Cannot parse bag id + timestamp from {img_path.name}")
    bag_id = int(m.group(1))
    ts = int(m.group(2))
    return bag_id, ts


def collect_nearest_raws(bag_path: Path, topic: str, target_ts_list):
    target_ts = np.asarray(target_ts_list, dtype=np.int64)
    best_dt = np.full(len(target_ts), np.iinfo(np.int64).max, dtype=np.int64)
    best_raw = [None] * len(target_ts)
    best_conn = [None] * len(target_ts)
    best_msg_ts = np.zeros(len(target_ts), dtype=np.int64)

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
                    best_msg_ts[i] = t

    if any(x is None for x in best_raw):
        raise RuntimeError(f"Failed to find nearest messages for all targets in {bag_path}")

    return best_conn, best_raw, best_msg_ts, best_dt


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
    if pc.shape[1] < 4:
        keep_n = max(1, min(len(pc), int(np.ceil(len(pc) * min_keep_ratio))))
        return pc[:keep_n]

    abs_v = np.abs(pc[:, 3])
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


def draw_pc(ax, pc: np.ndarray, title: str, mode: str, xlim, ylim, minimal: bool, point_size: float):
    if mode == "doppler":
        d = pc[:, 3]
        c = np.zeros((pc.shape[0], 3), dtype=np.float32)
        c[d > 0.15] = np.array([1.0, 0.2, 0.2])
        c[d < -0.15] = np.array([0.2, 0.2, 1.0])
        c[(d >= -0.15) & (d <= 0.15)] = np.array([0.05, 0.05, 0.05])
        ax.scatter(pc[:, 0], pc[:, 1], s=point_size, c=c)
    else:
        ax.scatter(pc[:, 0], pc[:, 1], s=point_size, c="black")

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    if not minimal:
        ax.set_title(title, fontsize=8, pad=2)


def main():
    parser = argparse.ArgumentParser(description="Generate truly synchronized Figure-5-style panel from smoke_cp RGB images and nearest radar frames.")
    parser.add_argument("--rgb_dir", default="docs/new_picture/smoke_cp_selected8")
    parser.add_argument("--topic", default="/radar_enhanced_pcl")
    parser.add_argument("--orig_mode", choices=["black", "doppler"], default="black")
    parser.add_argument("--min_keep_ratio", type=float, default=0.80)
    parser.add_argument("--point_size", type=float, default=0.95)
    parser.add_argument("--minimal", action="store_true")
    parser.add_argument(
        "--group_titles",
        default="Nighttime Query Frames,Daytime Reference Frames,Smoky/Rainy Query Frames,Daytime Reference Frames",
    )
    parser.add_argument("--out", default="docs/figures_doppler_new/figure5_style_panel_smoke_cp_synced.png")
    parser.add_argument("--show_dt", action="store_true", help="Show per-group nearest timestamp gap Δt in titles.")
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

    # Group target timestamps by bag id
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
        conns, raws, msg_ts, dts = collect_nearest_raws(bag_map[bag_id], args.topic, targets_by_bag[bag_id])
        for local_i, global_i in enumerate(idx_by_bag[bag_id]):
            msg = typestore.deserialize_ros1(raws[local_i], conns[local_i].msgtype)
            pcs[global_i] = pointcloud_msg_to_numpy(msg)
            dts_ns[global_i] = int(dts[local_i])

    if any(p is None for p in pcs):
        raise RuntimeError("Failed to resolve all synchronized point clouds.")
    if any(dt is None for dt in dts_ns):
        raise RuntimeError("Failed to resolve timestamp gaps for all synchronized pairs.")

    titles = [x.strip() for x in args.group_titles.split(",")]
    if len(titles) != 4:
        raise RuntimeError("--group_titles must contain exactly 4 comma-separated titles")

    fig = plt.figure(figsize=(16.5, 5.8), dpi=280)
    gs = fig.add_gridspec(2, 12, wspace=0.03, hspace=0.05)
    centers = []

    for gi in range(4):
        top_i = gi * 2
        bot_i = gi * 2 + 1

        top_pc = pcs[top_i]
        bot_pc = pcs[bot_i]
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

        c0 = gi * 3
        c1 = c0 + 1
        c2 = c0 + 2

        ax_img_t = fig.add_subplot(gs[0, c0])
        ax_img_t.imshow(Image.open(rgb_files[top_i]).convert("RGB"))
        ax_img_t.set_xticks([])
        ax_img_t.set_yticks([])
        if args.minimal:
            for sp in ax_img_t.spines.values():
                sp.set_visible(False)

        ax_org_t = fig.add_subplot(gs[0, c1])
        draw_pc(ax_org_t, top_pc, "Original", args.orig_mode, xlim, ylim, args.minimal, args.point_size)

        ax_ref_t = fig.add_subplot(gs[0, c2])
        draw_pc(ax_ref_t, top_rf, "Refined", "black", xlim, ylim, args.minimal, args.point_size)

        ax_img_b = fig.add_subplot(gs[1, c0])
        ax_img_b.imshow(Image.open(rgb_files[bot_i]).convert("RGB"))
        ax_img_b.set_xticks([])
        ax_img_b.set_yticks([])
        if args.minimal:
            for sp in ax_img_b.spines.values():
                sp.set_visible(False)

        ax_org_b = fig.add_subplot(gs[1, c1])
        draw_pc(ax_org_b, bot_pc, "Original", args.orig_mode, xlim, ylim, args.minimal, args.point_size)

        ax_ref_b = fig.add_subplot(gs[1, c2])
        draw_pc(ax_ref_b, bot_rf, "Refined", "black", xlim, ylim, args.minimal, args.point_size)

        bb_l = ax_img_t.get_position()
        bb_r = ax_ref_t.get_position()
        centers.append((bb_l.x0 + bb_r.x1) * 0.5)

    for i, cx in enumerate(centers):
        if args.show_dt:
            top_i = i * 2
            bot_i = i * 2 + 1
            dt_top_ms = dts_ns[top_i] / 1e6
            dt_bot_ms = dts_ns[bot_i] / 1e6
            title = f"{titles[i]}  (Δt: {dt_top_ms:.1f}/{dt_bot_ms:.1f} ms)"
        else:
            title = titles[i]
        fig.text(cx, 0.935, title, ha="center", va="center", fontsize=11, fontweight="semibold")

    caption = (
        "Figure 5-style qualitative results with true time synchronization. "
        "Each RGB image is paired with the nearest radar frame from smoke_cp bag at the same timestamp."
    )
    fig.text(0.5, 0.02, caption, ha="center", va="bottom", fontsize=10)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
