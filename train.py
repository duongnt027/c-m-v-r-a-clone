"""
CMVRA Training Script
=====================
Phase 1: Cross-modal alignment (contrastive, RGB anchor frozen)
Phase 2: Linear Evaluation Protocol (LEP) on aligned representations
Phase 3: Attention Fusion evaluation

Usage example:
    python train.py \
        --dataset ntu \
        --data_root /path/to/NTU \
        --train_split /path/to/train.txt \
        --val_split /path/to/val.txt \
        --modalities rgb ir depth skeleton \
        --num_classes 60 \
        --phase alignment \
        --epochs 50 \
        --batch_size 32 \
        --lr 1e-4 \
        --output_dir ./checkpoints \
        --device cuda
"""

import os
import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from datasets import NTUDataset, DAADataset
from models import (
    CLIPViPEncoder, SkeletonEncoder,
    CMVRAAligner, AttentionFusionHead, LinearClassifier
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_encoders(modalities, embed_dim, num_frames, img_size, clipvip_ckpt=None):
    """Build RGB anchor encoder and other-modality encoders."""
    rgb_enc_kwargs = dict(
        img_size=img_size, num_frames=num_frames,
        embed_dim=768, depth=12, num_heads=12
    )
    if clipvip_ckpt and os.path.exists(clipvip_ckpt):
        log.info(f"Loading CLIP-ViP from {clipvip_ckpt}")
        rgb_encoder = CLIPViPEncoder.from_pretrained(clipvip_ckpt, freeze=True, **rgb_enc_kwargs)
    else:
        log.warning("No CLIP-ViP checkpoint found – using randomly-initialised encoder.")
        rgb_encoder = CLIPViPEncoder(freeze=True, **rgb_enc_kwargs)

    other_encoders = {}
    non_rgb = [m for m in modalities if m != "rgb"]
    for mod in non_rgb:
        if mod == "skeleton":
            other_encoders[mod] = SkeletonEncoder(embed_dim=embed_dim)
        else:
            # IR, depth: same architecture as RGB but NOT frozen
            other_encoders[mod] = CLIPViPEncoder(
                img_size=img_size, num_frames=num_frames,
                embed_dim=embed_dim, depth=6, num_heads=8   # lighter
            )
    return rgb_encoder, other_encoders


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()


# ---------------------------------------------------------------------------
# Dataset factory
# ---------------------------------------------------------------------------

def make_dataloaders(args):
    ds_cls = NTUDataset if args.dataset == "ntu" else DAADataset
    common = dict(
        root=args.data_root,
        modalities=args.modalities,
        num_frames=args.num_frames,
        img_size=args.img_size,
    )
    train_ds = ds_cls(split_file=args.train_split, **common)
    val_ds   = ds_cls(split_file=args.val_split,   **common)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)
    log.info(f"Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")
    return train_dl, val_dl


# ---------------------------------------------------------------------------
# Phase 1: Alignment training
# ---------------------------------------------------------------------------

def train_alignment(args):
    device = torch.device(args.device)
    rgb_enc, other_enc = build_encoders(
        args.modalities, args.embed_dim, args.num_frames,
        args.img_size, args.clipvip_ckpt
    )
    aligner = CMVRAAligner(
        rgb_encoder=rgb_enc,
        other_encoders=other_enc,
        embed_dim=args.embed_dim,
        temperature=args.temperature,
    ).to(device)

    # Only train non-frozen params
    params = [p for p in aligner.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    train_dl, val_dl = make_dataloaders(args)
    os.makedirs(args.output_dir, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        aligner.train()
        epoch_loss = 0.0
        epoch_loss_dict: dict = {}

        for step, (batch, _labels) in enumerate(train_dl):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with autocast(enabled=(device.type == "cuda")):
                loss, loss_dict = aligner(batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            for k, v in loss_dict.items():
                epoch_loss_dict[k] = epoch_loss_dict.get(k, 0) + v

            if (step + 1) % 50 == 0:
                log.info(f"  Epoch {epoch} step {step+1}/{len(train_dl)} | loss={loss.item():.4f}")

        scheduler.step()
        n = len(train_dl)
        avg = epoch_loss / n
        avg_dict = {k: v / n for k, v in epoch_loss_dict.items()}
        log.info(f"Epoch {epoch}/{args.epochs} | avg_loss={avg:.4f} | {avg_dict}")

        if avg < best_loss:
            best_loss = avg
            ckpt = os.path.join(args.output_dir, "best_alignment.pt")
            torch.save(aligner.state_dict(), ckpt)
            log.info(f"  → saved checkpoint: {ckpt}")

    log.info("Alignment training complete.")
    return aligner


# ---------------------------------------------------------------------------
# Phase 2: Extract features → LEP evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features(aligner, dataloader, device, modality="rgb"):
    aligner.eval()
    all_feats, all_labels = [], []
    for batch, labels in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        embs = aligner.get_embeddings(batch)
        feat = embs.get(modality, list(embs.values())[0])
        all_feats.append(feat.cpu())
        all_labels.append(labels)
    return torch.cat(all_feats), torch.cat(all_labels)


def train_linear_probe(
    train_feats, train_labels,
    val_feats, val_labels,
    embed_dim, num_classes, device,
    lr=1e-3, epochs=50, batch_size=256
):
    classifier = LinearClassifier(embed_dim, num_classes).to(device)
    optimizer  = optim.Adam(classifier.parameters(), lr=lr, weight_decay=1e-4)
    criterion  = nn.CrossEntropyLoss()

    # Simple mini-batch loop on CPU tensors moved to device
    n_train = train_feats.shape[0]
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        classifier.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            xb = train_feats[idx].to(device)
            yb = train_labels[idx].to(device)
            logits = classifier(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Validation
        classifier.eval()
        with torch.no_grad():
            val_logits = classifier(val_feats.to(device))
            acc = accuracy(val_logits, val_labels.to(device))
        if acc > best_acc:
            best_acc = acc
        if epoch % 10 == 0:
            log.info(f"  [LEP] Epoch {epoch}/{epochs} | loss={epoch_loss/max(n_train//batch_size,1):.4f} | val_acc={acc:.4f}")

    log.info(f"  [LEP] Best val accuracy: {best_acc:.4f}")
    return best_acc


def run_lep_evaluation(aligner, train_dl, val_dl, args, device):
    results = {}
    non_rgb_mods = [m for m in args.modalities if m != "rgb"]
    all_mods = ["rgb"] + non_rgb_mods

    for mod in all_mods:
        log.info(f"Extracting {mod} features …")
        train_feats, train_labels = extract_features(aligner, train_dl, device, mod)
        val_feats,   val_labels   = extract_features(aligner, val_dl,   device, mod)
        log.info(f"  {mod}: train={train_feats.shape}, val={val_feats.shape}")
        acc = train_linear_probe(
            train_feats, train_labels, val_feats, val_labels,
            embed_dim=train_feats.shape[1], num_classes=args.num_classes,
            device=device
        )
        results[mod] = acc

    log.info("LEP Results:")
    for mod, acc in results.items():
        log.info(f"  {mod}: {acc*100:.2f}%")
    return results


# ---------------------------------------------------------------------------
# Phase 3: Attention fusion evaluation
# ---------------------------------------------------------------------------

def train_fusion(aligner, train_dl, val_dl, args, device):
    fusion = AttentionFusionHead(
        embed_dim=args.embed_dim,
        num_classes=args.num_classes,
    ).to(device)
    optimizer = optim.Adam(fusion.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0

    for epoch in range(1, args.fusion_epochs + 1):
        fusion.train()
        aligner.eval()
        for batch, labels in train_dl:
            batch  = {k: v.to(device) for k, v in batch.items()}
            labels = labels.to(device)
            with torch.no_grad():
                embs = aligner.get_embeddings(batch)
            logits = fusion(embs)
            loss   = criterion(logits, labels)
            optimizer.zero_grad(); loss.backward(); optimizer.step()

        # Val
        fusion.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch, labels in val_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                embs  = aligner.get_embeddings(batch)
                logits = fusion(embs)
                all_logits.append(logits.cpu()); all_labels.append(labels)
        acc = accuracy(torch.cat(all_logits), torch.cat(all_labels))
        best_acc = max(best_acc, acc)
        if epoch % 5 == 0:
            log.info(f"  [Fusion] Epoch {epoch}/{args.fusion_epochs} | val_acc={acc:.4f}")

    log.info(f"  [Fusion] Best acc: {best_acc:.4f}")
    return best_acc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--dataset",      default="ntu", choices=["ntu", "daa"])
    p.add_argument("--data_root",    required=True)
    p.add_argument("--train_split",  required=True)
    p.add_argument("--val_split",    required=True)
    p.add_argument("--modalities",   nargs="+", default=["rgb", "ir"])
    p.add_argument("--num_classes",  type=int,  default=60)
    p.add_argument("--num_frames",   type=int,  default=8)
    p.add_argument("--img_size",     type=int,  default=224)
    p.add_argument("--num_workers",  type=int,  default=4)
    # Model
    p.add_argument("--embed_dim",    type=int,  default=512)
    p.add_argument("--clipvip_ckpt", default=None)
    p.add_argument("--align_ckpt",   default=None, help="resume alignment checkpoint")
    # Training
    p.add_argument("--phase",        default="all",
                   choices=["alignment", "lep", "fusion", "all"])
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--fusion_epochs",type=int,   default=30)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--temperature",  type=float, default=0.07)
    p.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir",   default="./checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    log.info(f"Device: {device} | Modalities: {args.modalities} | Dataset: {args.dataset}")

    # Build model
    rgb_enc, other_enc = build_encoders(
        args.modalities, args.embed_dim, args.num_frames,
        args.img_size, args.clipvip_ckpt
    )
    aligner = CMVRAAligner(
        rgb_encoder=rgb_enc,
        other_encoders=other_enc,
        embed_dim=args.embed_dim,
        temperature=args.temperature,
    ).to(device)

    if args.align_ckpt and os.path.exists(args.align_ckpt):
        aligner.load_state_dict(torch.load(args.align_ckpt, map_location=device))
        log.info(f"Loaded alignment checkpoint: {args.align_ckpt}")

    train_dl, val_dl = make_dataloaders(args)
    results = {}

    if args.phase in ("alignment", "all"):
        aligner = train_alignment(args)

    if args.phase in ("lep", "all"):
        lep_results = run_lep_evaluation(aligner, train_dl, val_dl, args, device)
        results["lep"] = {k: round(v * 100, 2) for k, v in lep_results.items()}

    if args.phase in ("fusion", "all") and len(args.modalities) > 1:
        fusion_acc = train_fusion(aligner, train_dl, val_dl, args, device)
        results["fusion"] = round(fusion_acc * 100, 2)

    # Save results
    out_path = os.path.join(args.output_dir, "results.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"Results saved to {out_path}")
    log.info(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
