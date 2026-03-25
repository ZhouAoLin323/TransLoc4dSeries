#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg


def build_typestore(msg_dir: Path):
    typestore = get_typestore(Stores.ROS1_NOETIC)
    for name in ["RadarTargetExtended.msg", "RadarScanExtended.msg"]:
        msg_text = (msg_dir / name).read_text()
        typename = f"msgs_radar/{name[:-4]}"
        typestore.register(get_types_from_msg(msg_text, typename))
    return typestore


def target_to_xyz(target):
    rng = float(target.range)
    az = float(target.azimuth)
    el = float(target.elevation)

    ce = np.cos(el)
    x = rng * ce * np.cos(az)
    y = rng * ce * np.sin(az)
    z = rng * np.sin(el)
    v = float(target.velocity)
    return x, y, z, v


def sample_even_indices(length: int, count: int):
    if length <= count:
        return list(range(length))
    idx = np.linspace(0, length - 1, count)
    return [int(round(i)) for i in idx]


def parse_bag(bag_path: Path, typestore, max_radar_frames: int = 600):
    traj_xy = []
    radar_frames = []

    with Reader(str(bag_path)) as reader:
        gt_conns = [c for c in reader.connections if c.topic == "/ground_truth"]
        radar_conns = [c for c in reader.connections if c.topic == "/radar_scan"]

        if len(radar_conns) == 0:
            raise RuntimeError(f"No /radar_scan topic found in {bag_path}")

        if len(gt_conns) > 0:
            for conn, _, raw in reader.messages(connections=gt_conns):
                msg = typestore.deserialize_ros1(raw, conn.msgtype)
                if hasattr(msg, "pose") and hasattr(msg.pose, "pose"):
                    traj_xy.append((float(msg.pose.pose.position.x), float(msg.pose.pose.position.y)))

        for conn, _, raw in reader.messages(connections=radar_conns):
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            tgts = getattr(msg, "targets", [])
            if len(tgts) == 0:
                continue

            xyzv = np.asarray([target_to_xyz(t) for t in tgts], dtype=np.float32)
            radar_frames.append(xyzv)
            if len(radar_frames) >= max_radar_frames:
                break

    if len(radar_frames) == 0:
        raise RuntimeError(f"No valid radar frames parsed from {bag_path}")

    traj_xy = np.asarray(traj_xy, dtype=np.float32) if len(traj_xy) > 0 else None
    return traj_xy, radar_frames


def draw_velocity_bev(ax, frame_xyzv, title):
    x = frame_xyzv[:, 0]
    y = frame_xyzv[:, 1]
    v = frame_xyzv[:, 3]

    c = np.zeros((len(v), 3), dtype=np.float32)
    c[v > 0.15] = np.array([1.0, 0.2, 0.2])
    c[v < -0.15] = np.array([0.2, 0.2, 1.0])
    c[(v >= -0.15) & (v <= 0.15)] = np.array([0.05, 0.05, 0.05])

    ax.scatter(x, y, s=1.0, c=c)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def make_figure(traj_xy, radar_frames, out_path: Path, ncols: int = 4):
    fig = plt.figure(figsize=(4.0 * ncols, 7.2), dpi=220)
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.0, 1.05])

    ax_traj = fig.add_subplot(gs[0, :])
    if traj_xy is not None and len(traj_xy) > 1:
        ax_traj.plot(traj_xy[:, 0], traj_xy[:, 1], color="#1f77b4", linewidth=1.6)
        mark_ids = sample_even_indices(len(traj_xy), ncols)
        for i, idx in enumerate(mark_ids):
            ax_traj.scatter(traj_xy[idx, 0], traj_xy[idx, 1], color="#d62728", s=24)
            ax_traj.text(traj_xy[idx, 0], traj_xy[idx, 1], f"F{i+1}", fontsize=8)
    ax_traj.set_title("Ground-Truth Trajectory", fontsize=12)
    ax_traj.set_xlabel("x (m)")
    ax_traj.set_ylabel("y (m)")
    ax_traj.grid(True, linestyle=":", alpha=0.4)

    frame_ids = sample_even_indices(len(radar_frames), ncols)
    for i, fidx in enumerate(frame_ids):
        ax = fig.add_subplot(gs[1, i])
        draw_velocity_bev(ax, radar_frames[fidx], title=f"Radar BEV (F{i+1})")

    fig.suptitle("NTU4DRadLM 4D Radar Visualization (Velocity-aware)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize NTU4DRadLM .bag radar data into a publication-ready PNG.")
    parser.add_argument("--bag", required=True, help="Path to a sequence .bag file")
    parser.add_argument("--msg_dir", default="/root/autodl-tmp/TransLoc4D/4D_radar_dataset/msg", help="Directory containing RadarScanExtended.msg and RadarTargetExtended.msg")
    parser.add_argument("--out", default="docs/figures_doppler_new/figure_ntu4dradlm_visualization.png")
    parser.add_argument("--ncols", type=int, default=4)
    parser.add_argument("--max_radar_frames", type=int, default=600)
    args = parser.parse_args()

    bag_path = Path(args.bag)
    msg_dir = Path(args.msg_dir)
    out_path = Path(args.out)

    typestore = build_typestore(msg_dir)
    traj_xy, radar_frames = parse_bag(bag_path, typestore, max_radar_frames=args.max_radar_frames)
    make_figure(traj_xy, radar_frames, out_path, ncols=args.ncols)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
