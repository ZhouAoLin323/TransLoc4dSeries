#!/usr/bin/env python3
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def rounded_box(ax, x, y, w, h, text, fc="#bbaee0", ec="#7f74a6", fs=12, lw=1.2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2, txt=None, fs=11):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", lw=1.2, color="#2f2f2f"),
    )
    if txt:
        xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(xm, ym + 0.03, txt, fontsize=fs, ha="center", va="bottom")


def main():
    fig, ax = plt.subplots(figsize=(12, 6), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # main panel
    panel = FancyBboxPatch(
        (0.18, 0.12), 0.76, 0.78,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.4,
        edgecolor="#9a8fc0",
        facecolor="#d9d1ea",
    )
    ax.add_patch(panel)
    ax.text(0.58, 0.88, "Frequency Spectrum Enhancement (FSE)", ha="center", va="center", fontsize=15)

    # pure spectrum input block
    rounded_box(ax, 0.03, 0.42, 0.13, 0.16, "Doppler\nVelocity v", fc="#efcfaa", ec="#c19d73", fs=12)

    # inner fse blocks
    rounded_box(ax, 0.24, 0.55, 0.16, 0.13, "Velocity\nHistogram", fs=12)
    rounded_box(ax, 0.44, 0.55, 0.14, 0.13, "Normalize", fs=12)
    rounded_box(ax, 0.62, 0.55, 0.14, 0.13, "FSE Encoder", fs=12)

    rounded_box(ax, 0.31, 0.30, 0.16, 0.13, "Spectral\nEmbedding", fs=12)
    rounded_box(ax, 0.53, 0.30, 0.18, 0.13, "Feature\nProjection", fs=12)

    # output
    rounded_box(ax, 0.84, 0.42, 0.11, 0.13, "X_f", fc="#c3b5e5", ec="#7f74a6", fs=13)

    # arrows
    arrow(ax, 0.16, 0.50, 0.24, 0.61, "bin")
    arrow(ax, 0.40, 0.61, 0.44, 0.61)
    arrow(ax, 0.58, 0.61, 0.62, 0.61)
    arrow(ax, 0.76, 0.61, 0.89, 0.49)

    arrow(ax, 0.76, 0.61, 0.39, 0.36)
    arrow(ax, 0.47, 0.36, 0.53, 0.36)
    arrow(ax, 0.71, 0.36, 0.84, 0.49)

    ax.text(0.50, 0.48, r"h(v) = Hist(v),\; z_f = E(Norm(h(v)))", fontsize=12, ha="center")

    out = "docs/figures_doppler_new/figure_fse_style_pure_spectrum.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
