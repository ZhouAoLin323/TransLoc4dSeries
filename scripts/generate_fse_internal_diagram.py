#!/usr/bin/env python3
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, w, h, text, fc="#d9d1ea", ec="#8b7db8", fs=10, lw=1.2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2, txt=None, fs=9):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", lw=1.2, color="#333333"),
    )
    if txt:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.018, txt, ha="center", va="bottom", fontsize=fs)


def main():
    fig, ax = plt.subplots(figsize=(14, 6.8), dpi=240)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Panel
    panel = FancyBboxPatch(
        (0.03, 0.08), 0.94, 0.84,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=1.4,
        edgecolor="#9a8fc0",
        facecolor="#f3f0fb",
    )
    ax.add_patch(panel)
    ax.text(0.5, 0.91, "Frequency Spectrum Enhancement (FSE) - Internal Pipeline", ha="center", va="center", fontsize=15)

    # Stage labels
    ax.text(0.12, 0.82, "Input", fontsize=10, color="#5a5a5a", ha="center")
    ax.text(0.33, 0.82, "Spectrum Builder (Offline)", fontsize=10, color="#5a5a5a", ha="center")
    ax.text(0.60, 0.82, "Spectrum Encoder (Conv1D)", fontsize=10, color="#5a5a5a", ha="center")
    ax.text(0.86, 0.82, "Output", fontsize=10, color="#5a5a5a", ha="center")

    # Input branch
    box(ax, 0.06, 0.60, 0.14, 0.13, "Radar points\n(x,y,z,v,p)", fc="#f1d8ba", ec="#c39b6e", fs=10)
    box(ax, 0.06, 0.38, 0.14, 0.13, "Extract\n(v, p)", fc="#f1d8ba", ec="#c39b6e", fs=10)
    arrow(ax, 0.13, 0.60, 0.13, 0.51)

    # Spectrum builder
    box(ax, 0.26, 0.60, 0.15, 0.13, "Velocity\nbinning\n(K bins)", fs=10)
    box(ax, 0.26, 0.38, 0.15, 0.13, "Weighted\nHistogram\n(sum by p)", fs=10)
    box(ax, 0.26, 0.16, 0.15, 0.13, "L1 Normalize\n(+ epsilon)", fs=10)
    ax.text(0.335, 0.76, "Offline preprocessing", ha="center", va="center", fontsize=8.5, color="#6a5c8f")
    arrow(ax, 0.20, 0.44, 0.26, 0.66, "[v_min, v_max]")
    arrow(ax, 0.335, 0.60, 0.335, 0.51)
    arrow(ax, 0.335, 0.38, 0.335, 0.29)

    # Spectrum encoder detailed (matches FrequencyEncoder conv1d branch)
    box(ax, 0.50, 0.70, 0.17, 0.09, "Conv1D\n(1 -> hidden)", fs=9)
    box(ax, 0.50, 0.58, 0.17, 0.09, "ReLU", fs=9)
    box(ax, 0.50, 0.46, 0.17, 0.09, "Conv1D\n(hidden -> hidden)", fs=9)
    box(ax, 0.50, 0.34, 0.17, 0.09, "ReLU", fs=9)
    box(ax, 0.50, 0.22, 0.17, 0.09, "Global AvgPool1D", fs=9)
    box(ax, 0.73, 0.42, 0.15, 0.10, "Linear + ReLU", fs=9)
    box(ax, 0.73, 0.27, 0.15, 0.10, "Dropout", fs=9)
    box(ax, 0.88, 0.40, 0.08, 0.12, "Z_f\n(B x D_f)", fc="#c7b8e8", ec="#7d6aa9", fs=11)
    arrow(ax, 0.41, 0.225, 0.50, 0.745)
    arrow(ax, 0.585, 0.70, 0.585, 0.67)
    arrow(ax, 0.585, 0.58, 0.585, 0.55)
    arrow(ax, 0.585, 0.46, 0.585, 0.43)
    arrow(ax, 0.585, 0.34, 0.585, 0.31)
    arrow(ax, 0.67, 0.265, 0.73, 0.47)
    arrow(ax, 0.805, 0.42, 0.805, 0.37)
    arrow(ax, 0.88, 0.32, 0.88, 0.40)

    # Notes
    ax.text(0.5, 0.10, "Velocity binning and weighted histogram are offline; FSE uses Conv1D-ReLU-Conv1D-ReLU-GlobalPool-Linear-ReLU-Dropout.", ha="center", fontsize=10, color="#444")

    out = "docs/figures_doppler_new/figure_fse_internal_conv1d.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
