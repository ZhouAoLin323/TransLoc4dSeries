#!/usr/bin/env python3
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


@dataclass
class Candidate:
    bag_name: str
    frame_idx: int
    timestamp: int
    mean: float
    std: float
    grad: float
    image: Image.Image


def compute_metrics(img: Image.Image):
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    mean = float(arr.mean())
    std = float(arr.std())
    gx = np.diff(arr, axis=1)
    gy = np.diff(arr, axis=0)
    grad = float(np.sqrt((gx ** 2).mean() + (gy ** 2).mean()))
    return mean, std, grad


def collect_candidates(bag_path: Path, stride: int = 120, max_keep: int = 500):
    typestore = get_typestore(Stores.ROS1_NOETIC)
    cands = []
    with Reader(str(bag_path)) as reader:
        conns = [c for c in reader.connections if c.topic == '/rgb_cam/image_raw/compressed']
        for i, (conn, ts, raw) in enumerate(reader.messages(connections=conns)):
            if i % stride != 0:
                continue
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            img = Image.open(io.BytesIO(bytes(msg.data))).convert("RGB")
            mean, std, grad = compute_metrics(img)
            cands.append(Candidate(bag_path.name, i, ts, mean, std, grad, img))
            if len(cands) >= max_keep:
                break
    return cands


def pick_top(cands, score_fn, k):
    scored = sorted(cands, key=score_fn, reverse=True)
    return scored[:k]


def main():
    root = Path('/root/autodl-tmp/TransLoc4D-main/TransLoc4D/smoke_cp')
    bags = [root / 'smoke_2022-05-21_0.bag', root / 'smoke_2022-05-21_1.bag']

    all_cands = []
    for b in bags:
        all_cands.extend(collect_candidates(b, stride=120, max_keep=600))

    if len(all_cands) < 20:
        raise RuntimeError(f"Too few candidates: {len(all_cands)}")

    night = pick_top(all_cands, lambda c: (80 - c.mean) + 0.10 * c.std, 2)
    day = pick_top(all_cands, lambda c: c.mean + 0.35 * c.std + 0.05 * c.grad, 6)
    smoke = pick_top(all_cands, lambda c: c.mean - 1.2 * c.std - 0.6 * c.grad, 2)

    selected = [night[0], night[1], day[0], day[1], smoke[0], smoke[1], day[2], day[3]]

    out_dir = Path('/root/autodl-tmp/TransLoc4D-main/docs/new_picture/smoke_cp_selected8')
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = [
        '01_night_q', '02_night_ref',
        '03_day_q', '04_day_ref',
        '05_smoke_q', '06_smoke_ref',
        '07_day_q2', '08_day_ref2'
    ]

    for label, cand in zip(labels, selected):
        out_name = f"{label}_{cand.bag_name.replace('.bag','')}_{cand.timestamp}.jpg"
        cand.image.save(out_dir / out_name, quality=95)

    info_path = out_dir / 'selection_metrics.txt'
    with info_path.open('w') as f:
        for label, cand in zip(labels, selected):
            f.write(
                f"{label} | {cand.bag_name} | idx={cand.frame_idx} | ts={cand.timestamp} "
                f"| mean={cand.mean:.2f} std={cand.std:.2f} grad={cand.grad:.2f}\n"
            )

    print(f"Saved 8 selected images to: {out_dir}")
    print(f"Saved metrics: {info_path}")


if __name__ == '__main__':
    main()
