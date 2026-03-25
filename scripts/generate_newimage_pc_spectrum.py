#!/usr/bin/env python3
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_image_ts(path: Path):
    nums = re.findall(r"\d+", path.stem)
    if not nums:
        return None
    return int(nums[-1])


def to_microseconds(ts: int):
    # NTU pointcloud filenames are in microseconds (~1e15-1e16),
    # while image filenames here appear to be nanoseconds (~1e18).
    return ts // 1000 if ts > 10**18 else ts


def collect_ntu_pointclouds(root: Path):
    pcs = sorted(root.glob("ntu-rsvi/**/pointclouds/*.npy"))
    timestamps = np.asarray([int(p.stem) for p in pcs], dtype=np.int64)
    return pcs, timestamps


def nearest_pc_path(target_ts_us: int, pcs, pc_ts):
    pos = np.searchsorted(pc_ts, target_ts_us)
    if pos <= 0:
        return pcs[0], int(pc_ts[0])
    if pos >= len(pc_ts):
        return pcs[-1], int(pc_ts[-1])
    i0, i1 = pos - 1, pos
    if abs(int(pc_ts[i0]) - target_ts_us) <= abs(int(pc_ts[i1]) - target_ts_us):
        return pcs[i0], int(pc_ts[i0])
    return pcs[i1], int(pc_ts[i1])


def save_pointcloud_plot(pc: np.ndarray, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.6, 5.4), dpi=220)
    ax.scatter(pc[:, 0], pc[:, 1], s=0.8, c="black")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_spectrum_plot(pc: np.ndarray, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=220)
    if pc.shape[1] >= 4:
        v = pc[:, 3]
        bins = np.linspace(-3.0, 3.0, 61)
        hist, edges = np.histogram(v, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax.fill_between(centers, hist, color="#7b4ab3", alpha=0.35)
        ax.plot(centers, hist, color="#5b2a86", linewidth=1.3)
        ax.axvline(0.0, color="#6f6f6f", linestyle="--", linewidth=0.9)
        moving_ratio = float(np.mean(np.abs(v) > 0.15) * 100.0)
        ax.text(0.03, 0.92, f"|v|>0.15: {moving_ratio:.1f}%", transform=ax.transAxes, fontsize=9)
    else:
        ax.text(0.5, 0.5, "No Doppler channel", ha="center", va="center", fontsize=11)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Radial velocity")
    ax.set_ylabel("Density")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ws = Path("/root/autodl-tmp/TransLoc4D-main")
    image_dir = ws / "docs/newImage"
    dataset_root = Path("/root/autodl-tmp/TransLoc4D")
    out_dir = ws / "docs/figures_doppler_new/newImage_pc_spectrum"
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(image_dir.glob("*.jpg"))
    if len(images) == 0:
        raise RuntimeError(f"No images found in {image_dir}")

    pcs, pc_ts = collect_ntu_pointclouds(dataset_root)
    if len(pcs) == 0:
        raise RuntimeError("No NTU pointcloud files found.")

    map_lines = ["image, image_ts_ns, mapped_ts_us, delta_us, pointcloud_path, pc_plot, spectrum_plot"]

    for img in images:
        ts_ns = parse_image_ts(img)
        if ts_ns is None:
            continue
        ts_us = to_microseconds(ts_ns)

        pc_path, mapped_ts = nearest_pc_path(ts_us, pcs, pc_ts)
        delta = abs(mapped_ts - ts_us)

        pc = np.load(pc_path).astype(np.float32)

        stem = img.stem
        pc_plot = out_dir / f"{stem}_pointcloud.png"
        sp_plot = out_dir / f"{stem}_spectrum.png"

        save_pointcloud_plot(pc, pc_plot, title=f"Point Cloud (Δt={delta} us)")
        save_spectrum_plot(pc, sp_plot, title=f"Doppler Spectrum (Δt={delta} us)")

        map_lines.append(
            f"{img.name},{ts_ns},{mapped_ts},{delta},{pc_path},{pc_plot},{sp_plot}"
        )
        print(f"Done: {img.name} -> {pc_path.name} (Δt={delta} us)")

    mapping_file = out_dir / "mapping.csv"
    mapping_file.write_text("\n".join(map_lines), encoding="utf-8")
    print(f"Saved mapping: {mapping_file}")


if __name__ == "__main__":
    main()
