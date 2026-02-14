#!/usr/bin/env python3
"""Generate per-frame spectral features for TransLoc4D pointclouds.

For each .npy pointcloud (Nx5: xyz + doppler + power), build a doppler histogram
(weighted by power) with fixed bins, and save as *_freq.npz with key "spectrum".
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool, cpu_count
from typing import Iterable, Tuple

import numpy as np
from tqdm import tqdm


def iter_pointcloud_files(root: str) -> Iterable[str]:
    for dirpath, _, filenames in os.walk(root):
        if "pointclouds" not in dirpath:
            continue
        for name in filenames:
            if name.endswith(".npy"):
                yield os.path.join(dirpath, name)


def compute_spectrum(
    path: str,
    bins: int,
    doppler_min: float,
    doppler_max: float,
    normalize: bool,
) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError(f"Unexpected pointcloud shape: {arr.shape} at {path}")
    doppler = arr[:, 3]
    if arr.shape[1] >= 5:
        weights = arr[:, 4]
    else:
        weights = None
    hist, _ = np.histogram(doppler, bins=bins, range=(doppler_min, doppler_max), weights=weights)
    hist = hist.astype(np.float32)
    if normalize:
        denom = np.sum(hist) + 1e-8
        hist = hist / denom
    return hist


def process_one(args: Tuple[str, str, int, float, float, bool]) -> None:
    path, output_dir, bins, doppler_min, doppler_max, normalize = args
    stem = os.path.splitext(os.path.basename(path))[0]
    out_path = os.path.join(output_dir, f"{stem}_freq.npz")
    if os.path.exists(out_path):
        return
    spectrum = compute_spectrum(path, bins, doppler_min, doppler_max, normalize)
    np.savez_compressed(out_path, spectrum=spectrum)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-frame doppler histogram features")
    parser.add_argument("--dataset_root", required=True, help="Root dataset folder (contains */*/pointclouds/*.npy)")
    parser.add_argument("--output_dir", required=True, help="Output directory for *_freq.npz")
    parser.add_argument("--bins", type=int, default=128, help="Histogram bins")
    parser.add_argument("--doppler_min", type=float, default=0.0, help="Minimum doppler value")
    parser.add_argument("--doppler_max", type=float, default=1.0, help="Maximum doppler value")
    parser.add_argument("--no_normalize", action="store_true", help="Disable histogram normalization")
    parser.add_argument("--workers", type=int, default=0, help="Number of workers (0 -> auto)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    files = list(iter_pointcloud_files(args.dataset_root))
    if not files:
        raise RuntimeError(f"No pointcloud .npy files found under {args.dataset_root}")

    workers = args.workers if args.workers > 0 else max(1, cpu_count() - 1)
    job_args = [
        (p, args.output_dir, args.bins, args.doppler_min, args.doppler_max, not args.no_normalize)
        for p in files
    ]

    with Pool(processes=workers) as pool:
        for _ in tqdm(pool.imap_unordered(process_one, job_args), total=len(job_args), desc="Generating freq features"):
            pass


if __name__ == "__main__":
    main()
