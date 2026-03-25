#!/usr/bin/env python
import argparse
import csv
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_gps_csv(path):
    ts, n, e = [], [], []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ts.append(int(row["timestamp"]))
            n.append(float(row["northing"]))
            e.append(float(row["easting"]))
    ts = np.asarray(ts, dtype=np.int64)
    n = np.asarray(n, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    order = np.argsort(ts)
    return ts[order], n[order], e[order]


def nearest_point(ts_arr, n_arr, e_arr, target_ts):
    pos = np.searchsorted(ts_arr, target_ts)
    if pos <= 0:
        return n_arr[0], e_arr[0]
    if pos >= len(ts_arr):
        return n_arr[-1], e_arr[-1]
    i0, i1 = pos - 1, pos
    idx = i0 if abs(ts_arr[i0] - target_ts) <= abs(ts_arr[i1] - target_ts) else i1
    return n_arr[idx], e_arr[idx]


def draw_pc(ax, pc_path, title, color="#1f77b4", alpha=0.75):
    arr = np.load(pc_path).astype(np.float32)
    ax.scatter(arr[:, 0], arr[:, 1], s=0.8, c=color, alpha=alpha)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")


def draw_spectrum(ax, pc_path, title="Doppler Spectrum"):
    arr = np.load(pc_path).astype(np.float32)
    if arr.shape[1] >= 4:
        vel = arr[:, 3]
    else:
        vel = np.zeros((arr.shape[0],), dtype=np.float32)

    bins = np.linspace(-3.0, 3.0, 41)
    hist, edges = np.histogram(vel, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.fill_between(centers, hist, color="#7b4ab3", alpha=0.35)
    ax.plot(centers, hist, color="#5b2a86", linewidth=1.4)
    ax.axvline(0.0, color="#7f7f7f", linestyle="--", linewidth=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def add_arrow(fig, x0, y0, x1, y1, color="k", lw=1.1, style="->"):
    arrow = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        transform=fig.transFigure,
        arrowstyle=style,
        mutation_scale=10,
        linewidth=lw,
        color=color,
        alpha=0.95,
    )
    fig.patches.append(arrow)


def pick_query_indices(query_items, ncols):
    valid = [i for i, x in enumerate(query_items) if len(x.get("positives", [])) > 0]
    if len(valid) <= ncols:
        return valid
    ids = np.linspace(0, len(valid) - 1, ncols).round().astype(int)
    return [valid[i] for i in ids]


def make_schematic(db_pickle, q_pickle, out_path, ncols=3):
    db = load_pickle(db_pickle)
    q = load_pickle(q_pickle)

    selected_q = pick_query_indices(q, ncols)
    if len(selected_q) == 0:
        raise RuntimeError("No valid query samples with positives found in query pickle.")

    q_first_file = Path(q[selected_q[0]]["file"]).resolve()
    db_first_file = Path(db[0]["file"]).resolve()
    q_gps = q_first_file.parent.parent / "gps.csv"
    db_gps = db_first_file.parent.parent / "gps.csv"

    q_ts, q_n, q_e = load_gps_csv(q_gps)
    db_ts, db_n, db_e = load_gps_csv(db_gps)

    fig = plt.figure(figsize=(14.5, 9.5), dpi=220)
    fig.patch.set_facecolor("white")

    top_y0, top_h = 0.53, 0.40
    left_x0, left_w = 0.05, 0.34
    right_x0, right_w = 0.42, 0.53
    bottom_y0, bottom_h = 0.10, 0.34

    left_box = Rectangle((left_x0, top_y0), left_w, top_h, linewidth=1.3, linestyle="--", edgecolor="black", facecolor="#eef7ff", transform=fig.transFigure, zorder=-1)
    right_box = Rectangle((right_x0, top_y0), right_w, top_h, linewidth=1.3, linestyle="--", edgecolor="black", facecolor="#f8efe9", transform=fig.transFigure, zorder=-1)
    bottom_box = Rectangle((0.05, bottom_y0), 0.90, bottom_h, linewidth=1.3, linestyle="--", edgecolor="black", facecolor="#edf6ea", transform=fig.transFigure, zorder=-1)
    fig.patches.extend([left_box, right_box, bottom_box])

    ax_map = fig.add_axes([left_x0 + 0.02, top_y0 + 0.03, left_w - 0.04, top_h - 0.07])
    ax_map.plot(db_e, db_n, color="#42b3f5", linewidth=1.3, alpha=0.9)
    ax_map.plot(q_e, q_n, color="#f29f05", linewidth=1.6, alpha=0.95)

    pair_points = []
    for i, qi in enumerate(selected_q):
        q_path = Path(q[qi]["file"]).resolve()
        dbi = int(q[qi]["positives"][0])
        db_path = Path(db[dbi]["file"]).resolve()

        q_t = int(q_path.stem)
        db_t = int(db_path.stem)
        qn, qe = nearest_point(q_ts, q_n, q_e, q_t)
        dn, de = nearest_point(db_ts, db_n, db_e, db_t)

        ax_map.scatter(qe, qn, s=24, c="#d7301f", zorder=4)
        ax_map.scatter(de, dn, s=20, c="#225ea8", zorder=4)
        ax_map.plot([qe, de], [qn, dn], color="#8c8c8c", linestyle=":", linewidth=0.8)
        ax_map.text(qe, qn, f"Q{i+1}", fontsize=8, color="#7f0000")
        pair_points.append((q_path, db_path, dbi))

    ax_map.set_title("Trajectory Context (GPS)", fontsize=10)
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.set_aspect("equal", adjustable="box")

    row_gap = (top_h - 0.11) / len(pair_points)
    pc_w = 0.085
    pc_h = max(0.075, row_gap - 0.02)

    query_anchor_centers = []
    for i, (q_path, db_path, dbi) in enumerate(pair_points):
        y = top_y0 + top_h - 0.06 - (i + 1) * row_gap

        ax_q = fig.add_axes([right_x0 + 0.03, y, pc_w, pc_h])
        draw_pc(ax_q, q_path, "Raw 4D Radar", color="#2b59ff", alpha=0.75)

        ax_p = fig.add_axes([right_x0 + 0.16, y, pc_w, pc_h])
        draw_pc(ax_p, q_path, "Preprocessed", color="#1a1a1a", alpha=0.7)

        ax_s = fig.add_axes([right_x0 + 0.27, y, pc_w, pc_h])
        draw_spectrum(ax_s, q_path, title="Doppler Spectrum")

        ax_d = fig.add_axes([right_x0 + 0.40, y, pc_w, pc_h])
        ax_d.axis("off")
        ax_d.text(0.5, 0.55, "Motion-aware\nDescriptor", ha="center", va="center", fontsize=9)
        ax_d.add_patch(plt.Circle((0.32, 0.25), 0.06, color="#c97f2f", transform=ax_d.transAxes))
        ax_d.add_patch(plt.Circle((0.48, 0.25), 0.06, color="#d8a25c", transform=ax_d.transAxes))
        ax_d.add_patch(plt.Circle((0.64, 0.25), 0.06, color="#e6bf88", transform=ax_d.transAxes))

        add_arrow(fig, right_x0 + 0.13, y + pc_h * 0.52, right_x0 + 0.16, y + pc_h * 0.52)
        add_arrow(fig, right_x0 + 0.245, y + pc_h * 0.52, right_x0 + 0.27, y + pc_h * 0.52)
        add_arrow(fig, right_x0 + 0.355, y + pc_h * 0.52, right_x0 + 0.40, y + pc_h * 0.52)
        add_arrow(fig, right_x0 + 0.115, y + pc_h * 0.47, right_x0 + 0.27, y + pc_h * 0.20, color="#6a6a6a", lw=0.9)

        query_anchor_centers.append((right_x0 + 0.45, y + pc_h * 0.5))

    db_ax = fig.add_axes([0.76, bottom_y0 + 0.08, 0.09, 0.14])
    db_ax.axis("off")
    for k in range(3):
        db_ax.add_patch(plt.Circle((0.5, 0.25 + k * 0.22), 0.30, edgecolor="#555", facecolor="#e8e8e8" if k < 2 else "#d8d8d8", lw=1.1))
    db_ax.text(0.5, 0.95, "Database", ha="center", va="center", fontsize=10)

    q_ax = fig.add_axes([0.12, bottom_y0 + 0.10, 0.13, 0.12])
    q_ax.axis("off")
    draw_q_path = pair_points[0][0]
    q_inset = fig.add_axes([0.13, bottom_y0 + 0.11, 0.09, 0.09])
    draw_pc(q_inset, draw_q_path, "", color="#2b59ff", alpha=0.8)
    q_ax.text(0.5, 0.02, "Query", ha="center", va="bottom", fontsize=10)

    p_inset = fig.add_axes([0.25, bottom_y0 + 0.11, 0.09, 0.09])
    draw_pc(p_inset, draw_q_path, "", color="#1a1a1a", alpha=0.75)

    spec_ax = fig.add_axes([0.36, bottom_y0 + 0.11, 0.10, 0.09])
    spec_ax.axis("off")
    spec_in = fig.add_axes([0.365, bottom_y0 + 0.12, 0.09, 0.07])
    draw_spectrum(spec_in, draw_q_path, title="")

    desc_ax = fig.add_axes([0.49, bottom_y0 + 0.11, 0.11, 0.09])
    desc_ax.axis("off")
    desc_ax.text(0.5, 0.55, "Motion-aware\nDescriptor", ha="center", va="center", fontsize=9)
    for c, x in zip(["#556b2f", "#6b8e23", "#8fbc8f"], [0.30, 0.50, 0.70]):
        desc_ax.add_patch(plt.Circle((x, 0.25), 0.06, color=c, transform=desc_ax.transAxes))

    add_arrow(fig, 0.22, bottom_y0 + 0.155, 0.25, bottom_y0 + 0.155)
    add_arrow(fig, 0.34, bottom_y0 + 0.155, 0.36, bottom_y0 + 0.155)
    add_arrow(fig, 0.455, bottom_y0 + 0.155, 0.49, bottom_y0 + 0.155)
    add_arrow(fig, 0.60, bottom_y0 + 0.155, 0.76, bottom_y0 + 0.155)

    for x, y in query_anchor_centers:
        add_arrow(fig, x, y, 0.805, bottom_y0 + 0.22, color="#444", lw=0.9)

    fig.text(0.05, 0.95, "Task Pipeline of 4D Radar Place Recognition", fontsize=16, weight="bold")
    fig.text(
        0.05,
        0.045,
        "Each 4D radar scan is preprocessed and jointly encoded with Doppler-spectrum motion cues into a motion-aware global descriptor for place retrieval.",
        fontsize=11,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database_pickle", required=True)
    parser.add_argument("--query_pickle", required=True)
    parser.add_argument("--out_path", default="docs/figures_doppler_new/figure_task_process_schematic.png")
    parser.add_argument("--ncols", type=int, default=3)
    args = parser.parse_args()

    make_schematic(args.database_pickle, args.query_pickle, args.out_path, ncols=args.ncols)
    print(f"Saved: {args.out_path}")


if __name__ == "__main__":
    main()
