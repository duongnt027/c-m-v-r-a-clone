"""
cmvra/test_pipeline.py
======================
Smoke test: verifies every component runs without errors on synthetic data.
Run with:  python test_pipeline.py
No dataset or pretrained weights required.
"""

import torch
import torch.nn as nn
from models import (
    CLIPViPEncoder, SkeletonEncoder,
    CMVRAAligner, AttentionFusionHead, LinearClassifier,
    InfoNCELoss, ProjectionHead,
)


def make_fake_batch(modalities, B=4, T=8, H=224, W=224, device="cpu"):
    batch = {}
    for mod in modalities:
        if mod == "skeleton":
            batch[mod] = torch.randn(B, 3, 64, 25, 2).to(device)
        else:
            batch[mod] = torch.randn(B, 3, T, H, W).to(device)
    return batch


def test_encoders(device="cpu"):
    print("=== Test individual encoders ===")

    # Video encoder (small config for speed)
    enc = CLIPViPEncoder(
        img_size=64, patch_size=16, num_frames=4,
        embed_dim=256, depth=2, num_heads=4
    ).to(device)
    x = torch.randn(2, 3, 4, 64, 64).to(device)
    out = enc(x)
    assert out.shape == (2, 256), f"Expected (2,256), got {out.shape}"
    print(f"  CLIPViPEncoder OK: {out.shape}")

    # Skeleton encoder
    skel = SkeletonEncoder(num_joints=25, embed_dim=256).to(device)
    x = torch.randn(2, 3, 64, 25, 2).to(device)
    out = skel(x)
    assert out.shape == (2, 256), f"Expected (2,256), got {out.shape}"
    print(f"  SkeletonEncoder OK: {out.shape}")


def test_infonce(device="cpu"):
    print("=== Test InfoNCE loss ===")
    loss_fn = InfoNCELoss(temperature=0.07)
    z1 = torch.randn(8, 512); z1 = z1 / z1.norm(dim=-1, keepdim=True)
    z2 = torch.randn(8, 512); z2 = z2 / z2.norm(dim=-1, keepdim=True)
    z1, z2 = z1.to(device), z2.to(device)
    loss = loss_fn(z1, z2)
    assert loss.item() > 0
    print(f"  InfoNCE loss: {loss.item():.4f}  OK")


def test_alignment(device="cpu"):
    print("=== Test CMVRAAligner forward pass ===")
    modalities = ["rgb", "ir", "skeleton"]
    EMBED = 128

    rgb_enc = CLIPViPEncoder(
        img_size=64, patch_size=16, num_frames=4,
        embed_dim=256, depth=2, num_heads=4, freeze=True
    ).to(device)
    other_enc = {
        "ir":       CLIPViPEncoder(img_size=64, patch_size=16, num_frames=4,
                                   embed_dim=128, depth=2, num_heads=4),
        "skeleton": SkeletonEncoder(num_joints=25, embed_dim=128),
    }

    aligner = CMVRAAligner(
        rgb_encoder=rgb_enc,
        other_encoders=other_enc,
        embed_dim=EMBED,
        temperature=0.07,
        rgb_in_dim=256,
    ).to(device)

    batch = make_fake_batch(modalities, B=4, T=4, H=64, W=64, device=device)
    loss, loss_dict = aligner(batch)
    print(f"  total loss: {loss.item():.4f}  |  {loss_dict}  OK")

    embs = aligner.get_embeddings(batch)
    for k, v in embs.items():
        assert v.shape == (4, EMBED), f"{k}: expected (4,{EMBED}), got {v.shape}"
    print(f"  embeddings: {list(embs.keys())}  OK")
    return aligner, embs


def test_fusion(aligner, embs, device="cpu"):
    print("=== Test AttentionFusionHead ===")
    fusion = AttentionFusionHead(embed_dim=128, num_classes=60).to(device)
    logits = fusion(embs)
    assert logits.shape == (4, 60), f"Expected (4,60), got {logits.shape}"
    print(f"  fusion logits: {logits.shape}  OK")


def test_linear(device="cpu"):
    print("=== Test LinearClassifier ===")
    clf = LinearClassifier(embed_dim=128, num_classes=60).to(device)
    x = torch.randn(4, 128).to(device)
    logits = clf(x)
    assert logits.shape == (4, 60)
    print(f"  linear classifier: {logits.shape}  OK")


def test_backward(device="cpu"):
    print("=== Test backward pass ===")
    rgb_enc = CLIPViPEncoder(img_size=64, patch_size=16, num_frames=4,
                              embed_dim=256, depth=2, num_heads=4, freeze=True).to(device)
    other_enc = {
        "ir": CLIPViPEncoder(img_size=64, patch_size=16, num_frames=4,
                              embed_dim=128, depth=2, num_heads=4),
    }
    aligner = CMVRAAligner(rgb_enc, other_enc, embed_dim=128, rgb_in_dim=256).to(device)
    batch = make_fake_batch(["rgb", "ir"], B=4, T=4, H=64, W=64, device=device)
    loss, _ = aligner(batch)
    loss.backward()
    # Check at least one grad is non-None
    grads_exist = any(p.grad is not None for p in aligner.parameters() if p.requires_grad)
    assert grads_exist, "No gradients computed!"
    print(f"  backward OK, loss={loss.item():.4f}")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running smoke tests on device: {device}\n")

    test_encoders(device)
    test_infonce(device)
    aligner, embs = test_alignment(device)
    test_fusion(aligner, embs, device)
    test_linear(device)
    test_backward(device)

    print("\n✓ All smoke tests passed!")
