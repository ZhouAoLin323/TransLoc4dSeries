#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps


def split_strip_image(strip: Image.Image, ncols: int):
    w, h = strip.size
    tile_w = w // ncols
    images = []
    for i in range(ncols):
        left = i * tile_w
        right = w if i == ncols - 1 else (i + 1) * tile_w
        images.append(strip.crop((left, 0, right, h)))
    return images


def load_images(args):
    if args.strip:
        strip = Image.open(args.strip).convert("RGB")
        return split_strip_image(strip, args.ncols)

    if len(args.images) == 0:
        raise ValueError("Provide either --strip or --images")

    paths = [Path(p) for p in args.images]
    if len(paths) != args.ncols:
        raise ValueError(f"--images expects exactly {args.ncols} files")
    return [Image.open(p).convert("RGB") for p in paths]


def parse_labels(label_str: str, ncols: int):
    if not label_str:
        return [f"({i+1})" for i in range(ncols)]
    parts = [x.strip() for x in label_str.split(",") if x.strip()]
    if len(parts) != ncols:
        raise ValueError(f"--labels should contain exactly {ncols} items")
    return parts


def main():
    parser = argparse.ArgumentParser(description="Generate a publication-style panel from six small images.")
    parser.add_argument("--strip", help="Path to a single horizontal strip image containing all sub-images")
    parser.add_argument("--images", nargs="*", default=[], help="Paths to individual images (use instead of --strip)")
    parser.add_argument("--ncols", type=int, default=6)
    parser.add_argument("--labels", default="", help="Comma-separated labels, e.g. day,night,rain,...")
    parser.add_argument("--title", default="Qualitative Camera Samples")
    parser.add_argument("--caption", default="Representative camera frames under different appearance conditions.")
    parser.add_argument("--out", default="docs/figures_doppler_new/figure_six_camera_panel.png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--border", type=int, default=2)
    args = parser.parse_args()

    images = load_images(args)
    labels = parse_labels(args.labels, args.ncols)

    fig, axes = plt.subplots(1, args.ncols, figsize=(2.3 * args.ncols, 2.5), dpi=args.dpi)
    if args.ncols == 1:
        axes = [axes]

    for i, (ax, img, label) in enumerate(zip(axes, images, labels)):
        framed = ImageOps.expand(img, border=args.border, fill="white")
        ax.imshow(framed)
        ax.set_title(label, fontsize=9, pad=4)
        ax.axis("off")

    fig.suptitle(args.title, fontsize=13, y=1.02)
    fig.text(0.5, -0.02, args.caption, ha="center", va="top", fontsize=10)
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
