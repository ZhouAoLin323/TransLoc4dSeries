#!/usr/bin/env python3
import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_ts_from_name(path: Path):
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if digits == "":
        return None
    try:
        return int(digits)
    except ValueError:
        return None


def build_image_index(image_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [p for p in sorted(image_dir.glob("*")) if p.suffix.lower() in exts]
    entries = []
    for p in files:
        ts = parse_ts_from_name(p)
        if ts is not None:
            entries.append((ts, p))
    if len(entries) == 0:
        raise ValueError(f"No timestamped image files found in {image_dir}")
    entries.sort(key=lambda x: x[0])
    ts_arr = np.asarray([x[0] for x in entries], dtype=np.int64)
    return ts_arr, entries


def nearest_image(ts_arr, entries, target_ts):
    pos = np.searchsorted(ts_arr, target_ts)
    if pos <= 0:
        return entries[0][1]
    if pos >= len(ts_arr):
        return entries[-1][1]
    i0, i1 = pos - 1, pos
    idx = i0 if abs(ts_arr[i0] - target_ts) <= abs(ts_arr[i1] - target_ts) else i1
    return entries[idx][1]


def build_pred_map(query_items, topk=1):
    pred = {}
    for i, item in enumerate(query_items):
        positives = item.get("positives", [])
        if len(positives) == 0:
            continue
        pred[i] = positives[:topk]
    return pred


def pick_queries(query_items, ncols):
    valid = [i for i, item in enumerate(query_items) if len(item.get("positives", [])) > 0]
    if len(valid) == 0:
        raise RuntimeError("No valid queries with positives in query pickle.")
    if len(valid) <= ncols:
        return valid
    idx = np.linspace(0, len(valid) - 1, ncols).round().astype(int)
    return [valid[i] for i in idx]


def main():
    parser = argparse.ArgumentParser(description="Generate retrieval panel with real camera images.")
    parser.add_argument("--database_pickle", required=True)
    parser.add_argument("--query_pickle", required=True)
    parser.add_argument("--query_image_dir", required=True)
    parser.add_argument("--database_image_dir", required=True)
    parser.add_argument("--out_path", default="docs/figures_doppler_new/figure_real_image_retrieval.png")
    parser.add_argument("--ncols", type=int, default=4)
    parser.add_argument("--topk", type=int, default=1)
    args = parser.parse_args()

    db = load_pickle(args.database_pickle)
    q = load_pickle(args.query_pickle)
    pred_map = build_pred_map(q, topk=args.topk)

    q_ts_arr, q_entries = build_image_index(Path(args.query_image_dir))
    db_ts_arr, db_entries = build_image_index(Path(args.database_image_dir))

    selected = pick_queries(q, args.ncols)

    fig, axes = plt.subplots(2, len(selected), figsize=(4.2 * len(selected), 6.2), dpi=220)
    if len(selected) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for c, qi in enumerate(selected):
        q_pc = Path(q[qi]["file"])
        q_ts = parse_ts_from_name(q_pc)
        if q_ts is None:
            raise ValueError(f"Cannot parse timestamp from query file: {q_pc}")

        dbi = int(pred_map[qi][0])
        db_pc = Path(db[dbi]["file"])
        db_ts = parse_ts_from_name(db_pc)
        if db_ts is None:
            raise ValueError(f"Cannot parse timestamp from database file: {db_pc}")

        q_img_path = nearest_image(q_ts_arr, q_entries, q_ts)
        db_img_path = nearest_image(db_ts_arr, db_entries, db_ts)

        q_img = Image.open(q_img_path).convert("RGB")
        db_img = Image.open(db_img_path).convert("RGB")

        axes[0, c].imshow(q_img)
        axes[0, c].set_title(f"Query {qi}", fontsize=10)
        axes[0, c].axis("off")

        axes[1, c].imshow(db_img)
        axes[1, c].set_title(f"Top-1 DB {dbi}", fontsize=10)
        axes[1, c].axis("off")

    fig.suptitle("Real Camera Retrieval Examples", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
