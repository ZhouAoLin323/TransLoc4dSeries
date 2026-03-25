#!/usr/bin/env python3
"""Prepare and optionally run FSE-K sensitivity experiments.

This utility does three things for each K in a sweep:
1) Generate per-frame frequency features (doppler histograms) with K bins.
2) Create a model config with freq_input_dim=K.
3) Create a train config pointing freq_feature_dir to the K-specific feature folder.

Optionally, it can launch training and/or evaluation commands.
"""

from __future__ import annotations

import argparse
import configparser
import os
import subprocess
from pathlib import Path
from typing import List


def _read_cfg(path: Path) -> configparser.ConfigParser:
    cfg = configparser.ConfigParser()
    with path.open("r", encoding="utf-8") as f:
        cfg.read_file(f)
    return cfg


def _write_cfg(cfg: configparser.ConfigParser, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        cfg.write(f)


def _clone_cfg(src: configparser.ConfigParser) -> configparser.ConfigParser:
    dst = configparser.ConfigParser()
    if src.defaults():
        dst["DEFAULT"] = dict(src.defaults())
    for section in src.sections():
        dst[section] = dict(src[section])
    return dst


def _run(cmd: List[str], cwd: Path, dry_run: bool) -> None:
    print("[CMD]", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run/prepare FSE-K sensitivity sweep")
    parser.add_argument("--dataset_root", required=True, help="Dataset root containing */*/pointclouds/*.npy")
    parser.add_argument("--base_train_config", default="config/train/ntu-rsvi.txt")
    parser.add_argument("--base_model_config", default="config/model/transloc4d.txt")
    parser.add_argument("--ks", nargs="+", type=int, default=[32, 64, 128, 256])

    parser.add_argument("--freq_features_root", default="scripts/frequency_features_k_sweep")
    parser.add_argument("--generated_config_root", default="config/ablation/fse_k")

    parser.add_argument("--doppler_min", type=float, default=0.0)
    parser.add_argument("--doppler_max", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no_normalize", action="store_true")

    parser.add_argument("--prepare_only", action="store_true", help="Only generate features/configs, do not train/eval")
    parser.add_argument("--run_train", action="store_true", help="Launch training for each K")
    parser.add_argument("--run_eval", action="store_true", help="Launch eval for each K after training")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs written into generated train configs")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--eval_weights", default="", help="Optional explicit weights path for eval (single value for all Ks)")
    parser.add_argument("--dry_run", action="store_true")

    args = parser.parse_args()

    ws = Path(__file__).resolve().parents[2]
    train_base_path = (ws / args.base_train_config).resolve()
    model_base_path = (ws / args.base_model_config).resolve()
    features_root = (ws / args.freq_features_root).resolve()
    cfg_root = (ws / args.generated_config_root).resolve()

    train_base = _read_cfg(train_base_path)
    model_base = _read_cfg(model_base_path)

    for k in args.ks:
        if k <= 0:
            raise ValueError(f"K must be > 0, got {k}")

        tag = f"k{k}"
        feat_dir = features_root / tag
        model_cfg_out = cfg_root / f"transloc4d_{tag}.txt"
        train_cfg_out = cfg_root / f"ntu-rsvi_{tag}.txt"

        feat_cmd = [
            "python",
            "scripts/frequency/generate_frame_freq_features.py",
            "--dataset_root",
            args.dataset_root,
            "--output_dir",
            str(feat_dir),
            "--bins",
            str(k),
            "--doppler_min",
            str(args.doppler_min),
            "--doppler_max",
            str(args.doppler_max),
            "--workers",
            str(args.workers),
        ]
        if args.no_normalize:
            feat_cmd.append("--no_normalize")
        _run(feat_cmd, ws, args.dry_run)

        model_cfg = _clone_cfg(model_base)
        model_cfg["MODEL"]["freq_input_dim"] = str(k)
        _write_cfg(model_cfg, model_cfg_out)
        print(f"[OK] wrote model config: {model_cfg_out}")

        train_cfg = _clone_cfg(train_base)
        if "TRAIN" not in train_cfg:
            raise RuntimeError("Base train config missing [TRAIN] section")
        train_cfg["TRAIN"]["freq_feature_dir"] = str(feat_dir)
        train_cfg["TRAIN"]["epochs"] = str(args.epochs)
        _write_cfg(train_cfg, train_cfg_out)
        print(f"[OK] wrote train config: {train_cfg_out}")

        if args.prepare_only:
            continue

        if args.run_train:
            train_cmd = [
                "python",
                "scripts/train.py",
                "--config",
                str(train_cfg_out),
                "--model_config",
                str(model_cfg_out),
                "--gpu_id",
                str(args.gpu_id),
            ]
            _run(train_cmd, ws, args.dry_run)

        if args.run_eval:
            if args.eval_weights:
                weights = args.eval_weights
            else:
                print(
                    f"[WARN] --run_eval set for K={k} but --eval_weights not provided; skipping eval for this K."
                )
                continue
            eval_cmd = [
                "python",
                "scripts/eval.py",
                "--config",
                str(train_cfg_out),
                "--model_config",
                str(model_cfg_out),
                "--weights",
                str(weights),
                "--gpu_id",
                str(args.gpu_id),
            ]
            _run(eval_cmd, ws, args.dry_run)

    print("\nDone. FSE-K sweep preparation finished.")


if __name__ == "__main__":
    main()
