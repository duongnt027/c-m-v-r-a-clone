"""
CMVRA Evaluation Script
=======================
- Text-to-video retrieval (R@1, R@5, R@10, MedR)
- Per-modality linear evaluation table
- Cross-modal retrieval matrix

Usage:
    python evaluate.py \
        --align_ckpt ./checkpoints/best_alignment.pt \
        --dataset ntu \
        --data_root /path/to/NTU \
        --val_split /path/to/val.txt \
        --modalities rgb ir depth skeleton \
        --num_classes 60 \
        --device cuda
"""

import argparse
import json
import logging

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import NTUDataset, DAADataset
from models import CLIPViPEncoder, SkeletonEncoder, CMVRAAligner, LinearClassifier
from train import build_encoders, accuracy, train_linear_probe, extract_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------

def retrieval_metrics(query_embs: torch.Tensor, gallery_embs: torch.Tensor,
                      labels_q: torch.Tensor, labels_g: torch.Tensor,
                      ks=(1, 5, 10)):
    """
    Compute recall@k and median rank for cross-modal retrieval.
    Correct match = same class label (cross-instance retrieval).
    """
    sim = query_embs @ gallery_embs.T          # (Nq, Ng)
    n_q = sim.shape[0]
    results = {f"R@{k}": 0.0 for k in ks}
    ranks = []
    for i in range(n_q):
        sims_i = sim[i]
        # Sort by descending similarity
        order = sims_i.argsort(descending=True)
        # Positive indices: same label
        positives = (labels_g == labels_q[i]).nonzero(as_tuple=True)[0]
        # Rank of first positive (1-indexed)
        for rank_0, idx in enumerate(order):
            if idx in positives:
                ranks.append(rank_0 + 1)
                break
        # R@k
        for k in ks:
            top_k_labels = labels_g[order[:k]]
            if labels_q[i] in top_k_labels:
                results[f"R@{k}"] += 1

    for k in ks:
        results[f"R@{k}"] /= n_q
    results["MedR"] = float(torch.tensor(ranks, dtype=torch.float).median().item())
    return results


@torch.no_grad()
def cross_modal_retrieval(aligner, val_dl, device, query_mod="rgb", gallery_mod="ir"):
    aligner.eval()
    q_feats, q_labels = [], []
    g_feats, g_labels = [], []
    for batch, labels in val_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        embs  = aligner.get_embeddings(batch)
        if query_mod in embs:
            q_feats.append(embs[query_mod].cpu())
            q_labels.append(labels)
        if gallery_mod in embs:
            g_feats.append(embs[gallery_mod].cpu())
            g_labels.append(labels)
    if not q_feats or not g_feats:
        return {}
    qf = torch.cat(q_feats); ql = torch.cat(q_labels)
    gf = torch.cat(g_feats); gl = torch.cat(g_labels)
    metrics = retrieval_metrics(qf, gf, ql, gl)
    log.info(f"Retrieval {query_mod}→{gallery_mod}: {metrics}")
    return metrics


# ---------------------------------------------------------------------------
# Per-modality LEP table
# ---------------------------------------------------------------------------

def lep_table(aligner, train_dl, val_dl, args, device):
    modalities = ["rgb"] + [m for m in args.modalities if m != "rgb"]
    table = {}
    for mod in modalities:
        log.info(f"LEP: extracting {mod} …")
        tr_f, tr_l = extract_features(aligner, train_dl, device, mod)
        vl_f, vl_l = extract_features(aligner, val_dl,   device, mod)
        acc = train_linear_probe(
            tr_f, tr_l, vl_f, vl_l,
            embed_dim=tr_f.shape[1],
            num_classes=args.num_classes,
            device=device
        )
        table[mod] = round(acc * 100, 2)
        log.info(f"  {mod}: {table[mod]:.2f}%")
    return table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--align_ckpt",   required=True)
    p.add_argument("--dataset",      default="ntu", choices=["ntu", "daa"])
    p.add_argument("--data_root",    required=True)
    p.add_argument("--train_split",  required=True)
    p.add_argument("--val_split",    required=True)
    p.add_argument("--modalities",   nargs="+", default=["rgb", "ir"])
    p.add_argument("--num_classes",  type=int, default=60)
    p.add_argument("--num_frames",   type=int, default=8)
    p.add_argument("--img_size",     type=int, default=224)
    p.add_argument("--embed_dim",    type=int, default=512)
    p.add_argument("--clipvip_ckpt", default=None)
    p.add_argument("--batch_size",   type=int, default=32)
    p.add_argument("--num_workers",  type=int, default=4)
    p.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output",       default="eval_results.json")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    rgb_enc, other_enc = build_encoders(
        args.modalities, args.embed_dim, args.num_frames,
        args.img_size, args.clipvip_ckpt
    )
    aligner = CMVRAAligner(
        rgb_encoder=rgb_enc,
        other_encoders=other_enc,
        embed_dim=args.embed_dim,
    ).to(device)
    aligner.load_state_dict(torch.load(args.align_ckpt, map_location=device))
    log.info(f"Loaded: {args.align_ckpt}")

    ds_cls = NTUDataset if args.dataset == "ntu" else DAADataset
    common = dict(root=args.data_root, modalities=args.modalities,
                  num_frames=args.num_frames, img_size=args.img_size)
    train_ds = ds_cls(split_file=args.train_split, **common)
    val_ds   = ds_cls(split_file=args.val_split,   **common)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)
    val_dl   = DataLoader(val_ds,   args.batch_size, shuffle=False, num_workers=args.num_workers)

    all_results = {}

    # --- LEP table ---
    log.info("=== Linear Evaluation Protocol ===")
    all_results["lep"] = lep_table(aligner, train_dl, val_dl, args, device)

    # --- Cross-modal retrieval ---
    log.info("=== Cross-Modal Retrieval ===")
    non_rgb = [m for m in args.modalities if m != "rgb"]
    all_results["retrieval"] = {}
    for mod in non_rgb:
        key = f"rgb→{mod}"
        metrics = cross_modal_retrieval(aligner, val_dl, device, "rgb", mod)
        all_results["retrieval"][key] = metrics
        key2 = f"{mod}→rgb"
        metrics2 = cross_modal_retrieval(aligner, val_dl, device, mod, "rgb")
        all_results["retrieval"][key2] = metrics2

    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"Results saved to {args.output}")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
