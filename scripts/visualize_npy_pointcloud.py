#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def collect_npy_files(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".npy":
            raise ValueError(f"Input file is not .npy: {input_path}")
        return [input_path]

    pattern = "**/*.npy" if recursive else "*.npy"
    files = sorted(input_path.glob(pattern))
    if len(files) == 0:
        raise ValueError(f"No .npy files found under: {input_path}")
    return files


def pick_axes(view: str) -> tuple[int, int, str, str]:
    if view == "xy":
        return 0, 1, "X", "Y"
    if view == "xz":
        return 0, 2, "X", "Z"
    if view == "yz":
        return 1, 2, "Y", "Z"
    raise ValueError(f"Unsupported view: {view}")


def render_one(npy_path: Path, save_path: Path, view: str, point_size: float, dpi: int, mode: str):
    arr = np.load(npy_path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Expected shape [N, >=3], got {arr.shape} from {npy_path}")

    a0, a1, lx, ly = pick_axes(view)
    x = arr[:, a0]
    y = arr[:, a1]

    fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=dpi)

    if mode == "doppler" and arr.shape[1] >= 4:
        d = arr[:, 3]
        c = np.zeros((arr.shape[0], 3), dtype=np.float32)
        c[d > 0.15] = np.array([1.0, 0.2, 0.2])
        c[d < -0.15] = np.array([0.2, 0.2, 1.0])
        c[(d >= -0.15) & (d <= 0.15)] = np.array([0.05, 0.05, 0.05])
        ax.scatter(x, y, s=point_size, c=c)
    elif mode == "abs" and arr.shape[1] >= 4:
        d = np.abs(arr[:, 3])
        ax.scatter(x, y, s=point_size, c=d, cmap="viridis")
    else:
        ax.scatter(x, y, s=point_size, c="k")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(lx)
    ax.set_ylabel(ly)
    ax.set_title(npy_path.name)
    ax.grid(False)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Load .npy point cloud(s) and save visualization image(s).")
    parser.add_argument("--input", required=True, help="Path to a .npy file or a directory of .npy files")
    parser.add_argument("--out_dir", default="docs/figures", help="Directory to save PNG files")
    parser.add_argument("--view", default="xy", choices=["xy", "xz", "yz"], help="Projection view")
    parser.add_argument("--mode", default="doppler", choices=["doppler", "abs", "black"], help="Coloring mode")
    parser.add_argument("--point_size", type=float, default=1.0, help="Scatter point size")
    parser.add_argument("--dpi", type=int, default=220, help="Output image dpi")
    parser.add_argument("--recursive", action="store_true", help="Recursively search .npy under input directory")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    files = collect_npy_files(input_path, recursive=args.recursive)

    for p in files:
        save_path = out_dir / f"{p.stem}.png"
        render_one(p, save_path, args.view, args.point_size, args.dpi, args.mode)
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
