#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import faiss
import torch

from transloc4d.misc import TrainingParams
from transloc4d.models import get_model
from transloc4d.datasets import WholeDataset, ValSetTransform
from scripts.generate_paper_visuals import compute_embeddings


def ts_from_path(path_str: str) -> str:
    return Path(path_str).stem


def main():
    parser = argparse.ArgumentParser(description="Export retrieval pairs matching figure_retrieval_qualitative logic.")
    parser.add_argument("--database_pickle", required=True)
    parser.add_argument("--query_pickle", required=True)
    parser.add_argument("--config", default="config/train/ntu-rsvi.txt")
    parser.add_argument("--model_config", default="config/model/transloc4d.txt")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--ncols", type=int, default=4)
    parser.add_argument("--out_csv", default="docs/figures_doppler_new/retrieval_pairs_from_figure.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = TrainingParams(args.config, args.model_config, debug=False)
    model = get_model(params, device, args.weights)

    dataset = WholeDataset(
        args.database_pickle,
        args.query_pickle,
        input_transform=ValSetTransform(1, mean=params.norm_mean, std=params.norm_std),
        freq_feature_dir=params.freq_feature_dir,
        freq_feature_suffix=params.freq_feature_suffix,
        freq_feature_key=params.freq_feature_key,
        freq_feature_reduce=params.freq_feature_reduce,
    )

    embeddings = compute_embeddings(model, dataset, params, device)
    q = embeddings[:dataset.len_q].numpy().astype("float32")
    db = embeddings[dataset.len_q:].numpy().astype("float32")

    index = faiss.IndexFlatL2(q.shape[1])
    index.add(db)
    _, preds = index.search(q, 20)

    selected = []
    step = max(1, dataset.len_q // (args.ncols * 3))
    for qi in range(0, dataset.len_q, step):
        if len(dataset.get_non_negatives(qi)) > 0:
            selected.append(qi)
        if len(selected) >= args.ncols:
            break

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "slot",
            "query_idx",
            "db_top1_idx",
            "query_pc_path",
            "db_pc_path",
            "query_timestamp",
            "db_timestamp",
        ])

        for slot, qi in enumerate(selected, 1):
            dbi = int(preds[qi, 0])
            q_path = dataset.get_path(qi)
            db_path = dataset.get_path(dataset.len_q + dbi)
            writer.writerow([
                slot,
                qi,
                dbi,
                q_path,
                db_path,
                ts_from_path(q_path),
                ts_from_path(db_path),
            ])

    print(f"Saved: {out_csv}")
    print(f"Selected queries: {selected}")


if __name__ == "__main__":
    main()
