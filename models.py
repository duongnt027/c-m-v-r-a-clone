"""
CMVRA Models
============
1. CLIPViPEncoder      - wraps CLIP-ViP visual backbone (video transformer)
2. SkeletonEncoder     - lightweight skeleton encoder (GCN-style)
3. CMVRAAligner        - contrastive cross-modal alignment (InfoNCE)
4. AttentionFusionHead - multi-modal attention fusion for classification
5. LinearClassifier    - single-modality linear evaluation head
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Lightweight Video Encoder (CLIP-ViP substitute / backbone)
#    In the real experiment, you load microsoft/CLIP-ViP pretrained weights.
#    Here we provide a clean interface + a ViT-B/16-style stub.
# ---------------------------------------------------------------------------

class PatchEmbed3D(nn.Module):
    """Tubelet embedding for video ViT."""
    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 num_frames=8, embed_dim=768, tubelet_size=2):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2 * (num_frames // tubelet_size)
        self.proj = nn.Conv3d(
            in_chans, embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x):
        # x: (B, C, T, H, W)
        x = self.proj(x)                      # (B, D, t, h, w)
        B, D, t, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)      # (B, N, D)
        return x


class VideoTransformerBlock(nn.Module):
    def __init__(self, dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp  = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        h, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


class CLIPViPEncoder(nn.Module):
    """
    CLIP-ViP-style video encoder.
    In practice: load pretrained weights from
      https://hdvila.blob.core.windows.net/dataset/pretrain_clipvip_base_16.pt
    or via HuggingFace model hub if available.

    This implementation provides the same interface.
    Set `freeze=True` to use as frozen anchor (RGB branch).
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 8,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        freeze: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed3D(img_size, patch_size, 3, num_frames, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed  = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token,  std=0.02)

        self.blocks = nn.Sequential(
            *[VideoTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
              for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

        if freeze:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, T, H, W)
        returns: (B, D) CLS token embedding
        """
        B = x.shape[0]
        tokens = self.patch_embed(x)                         # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)               # (B, 1, D)
        tokens = torch.cat([cls, tokens], dim=1)             # (B, N+1, D)
        tokens = tokens + self.pos_embed[:, :tokens.shape[1]]
        tokens = self.blocks(tokens)
        tokens = self.norm(tokens)
        return tokens[:, 0]                                  # CLS → (B, D)

    @classmethod
    def from_pretrained(cls, ckpt_path: str, freeze: bool = True, **kwargs):
        """Load from a CLIP-ViP checkpoint (state_dict keyed under 'clipmodel')."""
        model = cls(freeze=False, **kwargs)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        # CLIP-ViP checkpoints may nest under 'clipmodel' or 'model'
        state = ckpt.get("clipmodel", ckpt.get("model", ckpt))
        # Keep only vision encoder weights
        vision_state = {
            k.replace("visual.", "").replace("vision_model.", ""): v
            for k, v in state.items()
            if "visual" in k or "vision" in k
        }
        missing, unexpected = model.load_state_dict(vision_state, strict=False)
        print(f"[CLIPViPEncoder] Loaded pretrained. missing={len(missing)}, unexpected={len(unexpected)}")
        if freeze:
            for p in model.parameters():
                p.requires_grad = False
        return model


# ---------------------------------------------------------------------------
# 2. Skeleton Encoder (simple GCN → pooling)
# ---------------------------------------------------------------------------

class GraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, A):
        super().__init__()
        self.register_buffer("A", A)
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
        self.bn   = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # x: (B, C, T, V)  A: (V, V)
        support = torch.einsum("bctv,vw->bctw", x, self.A)
        return F.relu(self.bn(self.conv(support)))


class SkeletonEncoder(nn.Module):
    """
    Lightweight skeleton encoder using stacked graph convolutions.
    Input: (B, C, T, V, M) with C=3, V=25, M=2 (NTU) or V=18, M=1 (DAA).
    Output: (B, embed_dim)
    """
    def __init__(self, num_joints=25, in_channels=3, embed_dim=512, num_persons=2):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_persons = num_persons

        # Simple normalised adjacency for NTU 25-joint skeleton
        A = self._build_adjacency(num_joints)
        self.register_buffer("A", A)

        self.layers = nn.ModuleList([
            GraphConv(in_channels, 64,  A),
            GraphConv(64,          128, A),
            GraphConv(128,         256, A),
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)   # pool T and V
        self.proj = nn.Linear(256 * num_persons, embed_dim)

    @staticmethod
    def _build_adjacency(num_joints: int) -> torch.Tensor:
        """Identity + uniform neighbourhood (placeholder)."""
        A = torch.eye(num_joints)
        # NTU 25-joint edges (simplified)
        edges = [
            (0,1),(1,2),(2,3),(2,4),(4,5),(5,6),(2,7),(7,8),(8,9),
            (0,10),(10,11),(11,12),(0,13),(13,14),(14,15),
            (0,16),(16,17),(17,18),(18,19),(19,20),(20,21),
            (0,22),(22,23),(23,24),
        ]
        for i, j in edges:
            if i < num_joints and j < num_joints:
                A[i, j] = 1; A[j, i] = 1
        # Row-normalise
        deg = A.sum(dim=1, keepdim=True).clamp(min=1)
        return A / deg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T, V, M)"""
        B, C, T, V, M = x.shape
        # Process each person independently
        person_feats = []
        for m in range(min(M, self.num_persons)):
            xm = x[..., m]                  # (B, C, T, V)
            for layer in self.layers:
                xm = layer(xm)
            feat = self.pool(xm).view(B, -1)  # (B, 256)
            person_feats.append(feat)
        # Pad missing persons with zeros
        while len(person_feats) < self.num_persons:
            person_feats.append(torch.zeros_like(person_feats[0]))
        feat = torch.cat(person_feats, dim=-1)   # (B, 256*M)
        return self.proj(feat)                   # (B, embed_dim)


# ---------------------------------------------------------------------------
# 3. Projection Head (used in contrastive alignment)
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 512, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


# ---------------------------------------------------------------------------
# 4. CMVRA Alignment Model
#    - RGB (anchor, frozen CLIP-ViP) + N other modality encoders
#    - InfoNCE / NT-Xent contrastive loss per pair
# ---------------------------------------------------------------------------

class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """
        Symmetric InfoNCE between two L2-normalised embedding sets.
        z_a, z_b: (B, D)
        """
        B = z_a.shape[0]
        logits = torch.matmul(z_a, z_b.T) / self.temperature  # (B, B)
        labels = torch.arange(B, device=z_a.device)
        loss_ab = F.cross_entropy(logits, labels)
        loss_ba = F.cross_entropy(logits.T, labels)
        return (loss_ab + loss_ba) / 2


class CMVRAAligner(nn.Module):
    """
    Full cross-modal alignment module.

    Usage:
        aligner = CMVRAAligner(
            rgb_encoder   = CLIPViPEncoder(freeze=True),
            other_encoders= {"ir": CLIPViPEncoder(), "depth": CLIPViPEncoder(),
                             "skeleton": SkeletonEncoder()},
            embed_dim     = 512,
        )
        loss = aligner(batch)   # batch is dict {modality: tensor}
    """

    def __init__(
        self,
        rgb_encoder: nn.Module,
        other_encoders: Dict[str, nn.Module],
        embed_dim: int = 512,
        temperature: float = 0.07,
        rgb_in_dim: int = 768,
    ):
        super().__init__()
        self.rgb_encoder    = rgb_encoder
        self.other_encoders = nn.ModuleDict(other_encoders)

        # One projection head per modality (including RGB)
        enc_dims = {k: getattr(v, "embed_dim", rgb_in_dim) for k, v in other_encoders.items()}
        self.proj_rgb   = ProjectionHead(rgb_in_dim, embed_dim)
        self.proj_others = nn.ModuleDict({
            k: ProjectionHead(d, embed_dim) for k, d in enc_dims.items()
        })
        self.loss_fn = InfoNCELoss(temperature)

    def encode_rgb(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat = self.rgb_encoder(x)
        return self.proj_rgb(feat)

    def encode_modality(self, name: str, x: torch.Tensor) -> torch.Tensor:
        feat = self.other_encoders[name](x)
        return self.proj_others[name](feat)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        """
        batch: {"rgb": ..., "ir": ..., ...}
        returns: total_loss, loss_dict
        """
        z_rgb = self.encode_rgb(batch["rgb"])
        total_loss = torch.zeros(1, device=z_rgb.device)
        loss_dict: Dict[str, float] = {}

        for name in self.other_encoders:
            if name in batch:
                z_other = self.encode_modality(name, batch[name])
                loss = self.loss_fn(z_rgb, z_other)
                total_loss = total_loss + loss
                loss_dict[f"loss_{name}"] = loss.item()

        return total_loss, loss_dict

    def get_embeddings(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Return all projected embeddings (for evaluation / retrieval)."""
        embs = {"rgb": self.encode_rgb(batch["rgb"])}
        for name in self.other_encoders:
            if name in batch:
                embs[name] = self.encode_modality(name, batch[name])
        return embs


# ---------------------------------------------------------------------------
# 5. Attention Fusion Head (multi-modal classification)
# ---------------------------------------------------------------------------

class AttentionFusionHead(nn.Module):
    """
    Fuses embeddings from N modalities via cross-attention, then classifies.
    Follows the CMVRA paper's 'attention-based fusion' after alignment.
    """

    def __init__(self, embed_dim: int = 512, num_classes: int = 60,
                 num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, embeddings: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        embeddings: dict of (B, D) tensors (one per modality)
        returns: (B, num_classes) logits
        """
        # Stack modalities as sequence tokens: (B, N_mod, D)
        stack = torch.stack(list(embeddings.values()), dim=1)
        # Self-attention over modality tokens
        attn_out, _ = self.attn(stack, stack, stack)
        attn_out = self.norm(attn_out + stack)
        # Pool over modalities
        fused = attn_out.mean(dim=1)             # (B, D)
        return self.classifier(fused)


# ---------------------------------------------------------------------------
# 6. Linear Classifier (for LEP evaluation)
# ---------------------------------------------------------------------------

class LinearClassifier(nn.Module):
    """
    Single linear layer on top of frozen encoder.
    Used for Linear Evaluation Protocol (LEP) in the paper.
    """
    def __init__(self, embed_dim: int = 512, num_classes: int = 60):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


# ---------------------------------------------------------------------------
# 7. Text Encoder (for retrieval evaluation, mirrors CLIP-ViP text tower)
# ---------------------------------------------------------------------------

class TextEncoder(nn.Module):
    """
    Simple transformer text encoder (mirrors CLIP text tower).
    For full retrieval experiments, replace with the CLIP-ViP text encoder.
    """
    def __init__(self, vocab_size=49408, embed_dim=512, max_len=77,
                 depth=6, num_heads=8):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed   = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.Sequential(
            *[VideoTransformerBlock(embed_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.proj = ProjectionHead(embed_dim, embed_dim)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: (B, L) → (B, D) normalised embedding"""
        x = self.token_embed(input_ids) + self.pos_embed[:, :input_ids.shape[1]]
        x = self.blocks(x)
        x = self.norm(x)
        # EOS token (last non-pad token)
        feat = x[:, 0]                           # use [CLS]-equivalent
        return self.proj(feat)
