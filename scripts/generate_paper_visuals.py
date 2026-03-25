#!/usr/bin/env python
import argparse
import os
import pickle
from pathlib import Path
import csv

import faiss
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from transloc4d.misc import TrainingParams
from transloc4d.models import get_model
from transloc4d.datasets import WholeDataset
from transloc4d.datasets import ValSetTransform
from transloc4d.datasets import test_collate_fn
from transloc4d.datasets.ego_vel_estimate import estimate_ego_vel


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def compute_embeddings(model, dataset, params, device):
    model.eval()
    quantizer = params.model_params.quantizer
    collate = test_collate_fn(
        dataset,
        quantizer,
        params.batch_split_size,
        params.model_params.input_representation,
    )
    loader = DataLoader(
        dataset,
        batch_size=params.val_batch_size,
        collate_fn=collate,
        shuffle=False,
        num_workers=params.num_workers,
        pin_memory=True,
    )

    embeds = torch.empty((len(dataset), 256), dtype=torch.float32)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            chunks = []
            for minibatch in batch:
                minibatch = {k: v.to(device) for k, v in minibatch.items()}
                out = model(minibatch)["global"]
                chunks.append(out)
            e = torch.cat(chunks, dim=0).cpu()
            s = i * params.val_batch_size
            t = min((i + 1) * params.val_batch_size, len(dataset))
            embeds[s:t] = e[: t - s]
    return embeds


def bev_points(arr):
    xy = arr[:, :2]
    x, y = xy[:, 0], xy[:, 1]
    return x, y


def plot_pc(ax, arr, title, mode="black"):
    if arr.shape[1] >= 4 and mode == "doppler":
        d = arr[:, 3]
        c = np.zeros((arr.shape[0], 3), dtype=np.float32)
        c[d > 0.15] = np.array([1.0, 0.2, 0.2])
        c[d < -0.15] = np.array([0.2, 0.2, 1.0])
        c[(d >= -0.15) & (d <= 0.15)] = np.array([0.05, 0.05, 0.05])
        ax.scatter(arr[:, 0], arr[:, 1], s=1.0, c=c)
    elif arr.shape[1] >= 4 and mode == "abs":
        d = np.abs(arr[:, 3])
        ax.scatter(arr[:, 0], arr[:, 1], s=1.0, c=d, cmap="viridis")
    else:
        ax.scatter(arr[:, 0], arr[:, 1], s=1.0, c="k")

    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def make_retrieval_figure(dataset, predictions, out_path, ncols=4):
    # Pick queries with valid positives and enough spread
    selected = []
    step = max(1, dataset.len_q // (ncols * 3))
    for q in range(0, dataset.len_q, step):
        if len(dataset.get_non_negatives(q)) > 0:
            selected.append(q)
        if len(selected) >= ncols:
            break

    fig, axes = plt.subplots(2, ncols, figsize=(4.0 * ncols, 6.2), dpi=200)
    if ncols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for c, q in enumerate(selected):
        q_path = dataset.get_path(q)
        db_pred_idx = int(predictions[q, 0])
        db_path = dataset.get_path(dataset.len_q + db_pred_idx)
        q_pc = np.load(q_path).astype(np.float32)
        db_pc = np.load(db_path).astype(np.float32)

        plot_pc(axes[0, c], q_pc, f"Query #{q}", mode="black")
        plot_pc(axes[1, c], db_pc, f"Top-1 Retrieved #{db_pred_idx}", mode="black")

    fig.suptitle("Qualitative Retrieval Results (4D Radar BEV)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_preprocess_figure(dataset, out_path):
    # Two samples from queries
    idxs = [0, min(dataset.len_q - 1, max(1, dataset.len_q // 3))]
    fig, axes = plt.subplots(3, 2, figsize=(8, 10), dpi=200)

    for c, q in enumerate(idxs):
        path = dataset.get_path(q)
        pc = np.load(path).astype(np.float32)

        plot_pc(axes[0, c], pc, f"Sample {c+1}: Relative velocity", mode="doppler")
        plot_pc(axes[1, c], pc, f"Sample {c+1}: Absolute motion", mode="abs")

        ok, _, refined = estimate_ego_vel(pc, retain_vel=False)
        if not ok or refined is None or len(refined) == 0:
            refined = pc
        plot_pc(axes[2, c], refined, f"Sample {c+1}: Refined point cloud", mode="black")

    row_labels = ["Relative Doppler", "Absolute motion", "Refined"]
    for r in range(3):
        axes[r, 0].set_ylabel(row_labels[r], fontsize=10)

    fig.suptitle("Preprocessing Visualization", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _timestamp_from_pc_path(pc_path):
    return int(Path(pc_path).stem)


def _gps_csv_from_pc_path(pc_path):
    # .../{query|database}/pointclouds/<timestamp>.npy -> .../{query|database}/gps.csv
    return Path(pc_path).resolve().parent.parent / "gps.csv"


def _read_gps_csv(gps_csv):
    ts, northing, easting = [], [], []
    with open(gps_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts.append(int(row["timestamp"]))
            northing.append(float(row["northing"]))
            easting.append(float(row["easting"]))
    ts = np.asarray(ts, dtype=np.int64)
    northing = np.asarray(northing, dtype=np.float64)
    easting = np.asarray(easting, dtype=np.float64)
    order = np.argsort(ts)
    return ts[order], northing[order], easting[order]


def _nearest_gps(ts_arr, northing_arr, easting_arr, target_ts):
    pos = np.searchsorted(ts_arr, target_ts)
    if pos == 0:
        return northing_arr[0], easting_arr[0]
    if pos >= len(ts_arr):
        return northing_arr[-1], easting_arr[-1]
    before = pos - 1
    after = pos
    if abs(ts_arr[before] - target_ts) <= abs(ts_arr[after] - target_ts):
        idx = before
    else:
        idx = after
    return northing_arr[idx], easting_arr[idx]


def make_gps_radar_substitute_figure(dataset, predictions, out_path, ncols=4):
    selected = []
    step = max(1, dataset.len_q // (ncols * 3))
    for q in range(0, dataset.len_q, step):
        if len(dataset.get_non_negatives(q)) > 0:
            selected.append(q)
        if len(selected) >= ncols:
            break

    q0_path = dataset.get_path(0)
    db0_path = dataset.get_path(dataset.len_q)
    q_gps_csv = _gps_csv_from_pc_path(q0_path)
    db_gps_csv = _gps_csv_from_pc_path(db0_path)

    q_ts, q_n, q_e = _read_gps_csv(q_gps_csv)
    db_ts, db_n, db_e = _read_gps_csv(db_gps_csv)

    fig = plt.figure(figsize=(4.2 * ncols, 8.6), dpi=200)
    gs = fig.add_gridspec(2, ncols, height_ratios=[1.05, 1.0])

    ax_traj = fig.add_subplot(gs[0, :])
    ax_traj.plot(q_e, q_n, color="#f6a21a", linewidth=1.8, label="Query trajectory")
    ax_traj.plot(db_e, db_n, color="#3f8efc", linewidth=1.4, alpha=0.9, label="Database trajectory")

    for i, q in enumerate(selected):
        db_pred_idx = int(predictions[q, 0])

        q_path = dataset.get_path(q)
        db_path = dataset.get_path(dataset.len_q + db_pred_idx)
        q_pc = np.load(q_path).astype(np.float32)
        db_pc = np.load(db_path).astype(np.float32)

        q_ts_target = _timestamp_from_pc_path(q_path)
        db_ts_target = _timestamp_from_pc_path(db_path)
        qn, qe = _nearest_gps(q_ts, q_n, q_e, q_ts_target)
        dn, de = _nearest_gps(db_ts, db_n, db_e, db_ts_target)

        ax_traj.scatter(qe, qn, color="#ff6b35", s=35, zorder=3)
        ax_traj.scatter(de, dn, color="#1f77b4", s=30, zorder=3)
        ax_traj.plot([qe, de], [qn, dn], color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
        ax_traj.text(qe, qn, f"Q{i+1}", fontsize=8, color="#7f2704")

        ax_pc = fig.add_subplot(gs[1, i])
        ax_pc.scatter(q_pc[:, 0], q_pc[:, 1], s=0.8, c="#ff8c42", alpha=0.85, label="Query")
        ax_pc.scatter(db_pc[:, 0], db_pc[:, 1], s=0.8, c="#4f86f7", alpha=0.55, label="Top-1")
        ax_pc.set_aspect("equal", adjustable="box")
        ax_pc.set_xticks([])
        ax_pc.set_yticks([])
        ax_pc.set_title(f"Q{i+1} vs Top-1", fontsize=10)

    ax_traj.set_title("GPS Trajectory Context with Retrieval Pairs", fontsize=13)
    ax_traj.set_xlabel("Easting (m)")
    ax_traj.set_ylabel("Northing (m)")
    ax_traj.grid(True, linestyle=":", alpha=0.4)
    ax_traj.legend(loc="best", fontsize=9)

    handles, labels = fig.axes[-1].get_legend_handles_labels()
    if handles and labels:
        fig.axes[-1].legend(handles, labels, loc="lower right", fontsize=8)

    fig.suptitle("Qualitative Substitute: GPS + 4D Radar Retrieval", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--database_pickle", required=True)
    ap.add_argument("--query_pickle", required=True)
    ap.add_argument("--config", default="config/train/ntu-rsvi.txt")
    ap.add_argument("--model_config", default="config/model/transloc4d.txt")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--gpu_id", type=int, default=0)
    ap.add_argument("--out_dir", default="docs/figures")
    args = ap.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = TrainingParams(args.config, args.model_config, debug=False)
    model = get_model(params, device, args.weights)

    test_set = WholeDataset(
        args.database_pickle,
        args.query_pickle,
        input_transform=ValSetTransform(1, mean=params.norm_mean, std=params.norm_std),
        freq_feature_dir=params.freq_feature_dir,
        freq_feature_suffix=params.freq_feature_suffix,
        freq_feature_key=params.freq_feature_key,
        freq_feature_reduce=params.freq_feature_reduce,
    )

    embeddings = compute_embeddings(model, test_set, params, device)
    q = embeddings[: test_set.len_q].numpy().astype("float32")
    db = embeddings[test_set.len_q :].numpy().astype("float32")

    index = faiss.IndexFlatL2(q.shape[1])
    index.add(db)
    _, preds = index.search(q, 20)

    retrieval_out = out_dir / "figure_retrieval_qualitative.png"
    preprocess_out = out_dir / "figure_preprocess_examples.png"
    gps_radar_out = out_dir / "figure_gps_radar_substitute.png"
    make_retrieval_figure(test_set, preds, retrieval_out)
    make_preprocess_figure(test_set, preprocess_out)
    make_gps_radar_substitute_figure(test_set, preds, gps_radar_out)

    print(f"Saved: {retrieval_out}")
    print(f"Saved: {preprocess_out}")
    print(f"Saved: {gps_radar_out}")


if __name__ == "__main__":
    main()
