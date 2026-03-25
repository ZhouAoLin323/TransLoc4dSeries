#!/usr/bin/env python3
"""Monitor K=32 training and automatically continue K=64/128/256.

This script is intended for long-running unattended execution:
1) Wait for an existing K=32 training process to finish (if running).
2) Launch K=64, K=128, K=256 sequentially.
3) Collect best metrics from each run and write a summary CSV/JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional, List


@dataclass
class KRunSummary:
    k: int
    status: str
    run_dir: str
    best_epoch: Optional[int]
    best_r1: Optional[float]
    start_time: str
    end_time: str
    note: str = ""


def run_cmd(cmd: List[str], cwd: Path, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    print("[CMD]", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=str(cwd), env=env, check=False)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ps_contains(pattern: str) -> bool:
    proc = subprocess.run(
        ["bash", "-lc", f"ps -ef | grep -E '{pattern}' | grep -v grep | wc -l"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(proc.stdout.strip()) > 0
    except Exception:
        return False


def wait_until_not_running(k: int, poll_sec: int = 60) -> None:
    pattern = rf"scripts/train.py --config .*/ntu-rsvi_k{k}\.txt"
    while ps_contains(pattern):
        print(f"[WAIT] K={k} training still running... ({now_str()})", flush=True)
        time.sleep(poll_sec)


def latest_run_dir(weights_dir: Path, k: int) -> Optional[Path]:
    # Supports variants like:
    #   YYYYMMDD_HHMM_transloc4d_ntu-rsvi_k{K}
    #   YYYYMMDD_HHMM_transloc4d_k{K}_ntu-rsvi_k{K}
    candidates = sorted(weights_dir.glob(f"*_ntu-rsvi_k{k}"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def read_best_metrics(run_dir: Path) -> tuple[Optional[int], Optional[float], str]:
    best_json = run_dir / "model_best.json"
    if not best_json.exists():
        return None, None, "model_best.json missing"
    try:
        payload = json.loads(best_json.read_text(encoding="utf-8"))
        return payload.get("best_epoch"), payload.get("best_r@1"), ""
    except Exception as exc:
        return None, None, f"failed to parse model_best.json: {exc}"


def append_summaries(out_csv: Path, out_json: Path, items: List[KRunSummary]) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["k", "status", "run_dir", "best_epoch", "best_r1", "start_time", "end_time", "note"],
        )
        if not file_exists:
            writer.writeheader()
        for item in items:
            writer.writerow(asdict(item))

    existing = []
    if out_json.exists():
        try:
            existing = json.loads(out_json.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = []
        except Exception:
            existing = []
    existing.extend([asdict(x) for x in items])
    out_json.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def _resolve_conda(conda_executable: str) -> str:
    if conda_executable:
        return conda_executable
    found = shutil.which("conda")
    if found:
        return found
    fallback = "/root/miniconda3/bin/conda"
    if os.path.exists(fallback):
        return fallback
    raise FileNotFoundError("Cannot find conda executable. Set --conda_executable explicitly.")


def launch_k(ws: Path, dataset_root: str, k: int, workers: int, gpu_id: int, conda_executable: str) -> int:
    cmd = [
        conda_executable,
        "run",
        "-n",
        "transloc4d",
        "python",
        "scripts/frequency/run_fse_k_sweep.py",
        "--dataset_root",
        dataset_root,
        "--ks",
        str(k),
        "--run_train",
        "--gpu_id",
        str(gpu_id),
        "--workers",
        str(workers),
    ]
    cp = run_cmd(cmd, cwd=ws)
    return cp.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor K=32 then continue K=64/128/256 automatically")
    parser.add_argument("--dataset_root", default="/root/autodl-tmp/TransLoc4D")
    parser.add_argument("--ks", nargs="+", type=int, default=[32, 64, 128, 256])
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--poll_sec", type=int, default=60)
    parser.add_argument("--results_csv", default="docs/ablation/fse_k_train_results.csv")
    parser.add_argument("--results_json", default="docs/ablation/fse_k_train_results.json")
    parser.add_argument("--conda_executable", default="", help="Path to conda binary; auto-detected if empty")
    parser.add_argument(
        "--wait_first_if_running",
        action="store_true",
        help="If first K is currently running, wait for it to finish instead of relaunching.",
    )
    args = parser.parse_args()

    ws = Path(__file__).resolve().parents[2]
    conda_executable = _resolve_conda(args.conda_executable)
    weights_dir = ws / "weights"
    out_csv = ws / args.results_csv
    out_json = ws / args.results_json

    collected: List[KRunSummary] = []

    for idx, k in enumerate(args.ks):
        start = now_str()

        if idx == 0 and args.wait_first_if_running:
            pattern = rf"scripts/train.py --config .*/ntu-rsvi_k{k}\.txt"
            if ps_contains(pattern):
                print(f"[INFO] Detected active K={k} training; waiting for completion...", flush=True)
                wait_until_not_running(k, poll_sec=args.poll_sec)
                end = now_str()
                run_dir = latest_run_dir(weights_dir, k)
                if run_dir is None:
                    collected.append(KRunSummary(k, "failed", "", None, None, start, end, "run dir not found after wait"))
                else:
                    best_epoch, best_r1, note = read_best_metrics(run_dir)
                    status = "ok" if best_epoch is not None else "failed"
                    collected.append(KRunSummary(k, status, str(run_dir), best_epoch, best_r1, start, end, note))
                append_summaries(out_csv, out_json, collected[-1:])
                continue

        ret = launch_k(ws, args.dataset_root, k, args.workers, args.gpu_id, conda_executable)
        end = now_str()

        run_dir = latest_run_dir(weights_dir, k)
        if ret != 0:
            note = f"training command exit code={ret}"
            collected.append(KRunSummary(k, "failed", str(run_dir) if run_dir else "", None, None, start, end, note))
            append_summaries(out_csv, out_json, collected[-1:])
            print(f"[ERROR] K={k} failed ({note}). Stop queue.", flush=True)
            break

        if run_dir is None:
            collected.append(KRunSummary(k, "failed", "", None, None, start, end, "run dir not found"))
            append_summaries(out_csv, out_json, collected[-1:])
            print(f"[ERROR] K={k} finished but run dir not found. Stop queue.", flush=True)
            break

        best_epoch, best_r1, note = read_best_metrics(run_dir)
        status = "ok" if best_epoch is not None else "failed"
        collected.append(KRunSummary(k, status, str(run_dir), best_epoch, best_r1, start, end, note))
        append_summaries(out_csv, out_json, collected[-1:])

        print(
            f"[DONE] K={k} status={status}, best_epoch={best_epoch}, best_r1={best_r1}, run={run_dir}",
            flush=True,
        )

    print("[ALL DONE] Queue finished.")


if __name__ == "__main__":
    main()
