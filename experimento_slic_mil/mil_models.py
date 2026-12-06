"""Unified implementations of 5 MIL aggregator families for TCGA-RCC WSI classification.

Families implemented (all sharing input [N, 1024] -> slide logits [1, C]):
  1. abmil    — Gated Attention-Based MIL (Ilse et al., 2018)
  2. clam_sb  — CLAM Single-Branch with top-k instance clustering loss (Lu et al., 2021)
  3. dtfd     — Double-Tier Feature Distillation MIL with pseudo-bags (Zhang et al., 2022)
  4. transmil — Transformer MIL with Nystrom Attention + 2D PPEG (Shao et al., 2021)
  5. mambamil — SR-Mamba MIL (uses official mamba_ssm on CUDA if installed, or fast
                MPS/CPU-compatible multi-scale gated selective-conv SSM fallback)
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

import config

ModelFamily = Literal["abmil", "clam_sb", "dtfd", "transmil", "mambamil"]

MODEL_METADATA: dict[str, dict[str, str]] = {
    "abmil": {
        "display_name": "ABMIL",
        "reference": "Ilse et al., 2018",
        "description": "Gated Attention MIL (conjunto não ordenado, atenção por instância).",
    },
    "clam_sb": {
        "display_name": "CLAM-SB",
        "reference": "Lu et al., 2021",
        "description": "Gated Attention + clustering auxiliar de instâncias top-k positivas/negativas.",
    },
    "dtfd": {
        "display_name": "DTFD-MIL",
        "reference": "Zhang et al., 2022",
        "description": "Double-Tier Feature Distillation dividindo a bag em M=4 pseudo-bags.",
    },
    "transmil": {
        "display_name": "TransMIL",
        "reference": "Shao et al., 2021",
        "description": "Transformer com Nyström Attention (O(N)) + PPEG convolucional 2D.",
    },
    "mambamil": {
        "display_name": "MambaMIL",
        "reference": "Yang et al., 2024",
        "description": "Sequence-Reordered State-Space MIL (mamba_ssm em CUDA ou SR-SSM vetorizado em MPS/CPU).",
    },
}


class GatedAttentionPool(nn.Module):
    """Reusable Gated Attention pooling block (V tanh * U sigmoid -> w -> softmax)."""

    def __init__(self, hidden_dim: int, attn_dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.attn_v = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh(), nn.Dropout(dropout))
        self.attn_u = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim), nn.Sigmoid(), nn.Dropout(dropout)
        )
        self.attn_w = nn.Linear(attn_dim, 1)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_scores = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(-1)  # [N]
        weights = F.softmax(raw_scores, dim=0)  # [N]
        pooled = torch.sum(weights.unsqueeze(-1) * h, dim=0, keepdim=True)  # [1, D]
        return pooled, weights, raw_scores


# ---------------------------------------------------------------------------
# 1. ABMIL (Ilse et al., 2018)
# ---------------------------------------------------------------------------
class GatedABMIL(nn.Module):
    """Gated Attention-Based MIL."""

    def __init__(
        self,
        in_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.MIL_HIDDEN_DIM,
        attn_dim: int = config.MIL_ATTN_DIM,
        num_classes: int = len(config.CLASSES),
        dropout: float = config.MIL_DROPOUT,
    ) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.pool = GatedAttentionPool(hidden_dim, attn_dim, dropout=0.0)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.ndim == 3:
            bag = bag.squeeze(0)
        h = self.projector(bag)
        z, attn, _ = self.pool(h)
        return self.classifier(z), attn

    def compute_loss(
        self, bag: torch.Tensor, target: torch.Tensor, criterion: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = self.forward(bag)
        return criterion(logits, target), logits


# ---------------------------------------------------------------------------
# 2. CLAM-SB (Lu et al., 2021)
# ---------------------------------------------------------------------------
class CLAMSingleBranch(nn.Module):
    """CLAM Single-Branch with class-specific top-k instance clustering regularization."""

    def __init__(
        self,
        in_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.MIL_HIDDEN_DIM,
        attn_dim: int = config.MIL_ATTN_DIM,
        num_classes: int = len(config.CLASSES),
        dropout: float = config.MIL_DROPOUT,
        k_sample: int = 8,
        bag_weight: float = 0.7,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.k_sample = k_sample
        self.bag_weight = bag_weight

        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.pool = GatedAttentionPool(hidden_dim, attn_dim, dropout=dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        # One binary instance-level classifier per class (in-class vs out-of-class)
        self.instance_classifiers = nn.ModuleList(
            [nn.Linear(hidden_dim, 2) for _ in range(num_classes)]
        )
        self.instance_loss_fn = nn.CrossEntropyLoss()

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.ndim == 3:
            bag = bag.squeeze(0)
        h = self.projector(bag)
        z, attn, _ = self.pool(h)
        return self.classifier(z), attn

    def compute_loss(
        self, bag: torch.Tensor, target: torch.Tensor, criterion: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.ndim == 3:
            bag = bag.squeeze(0)
        h = self.projector(bag)
        z, _, raw_scores = self.pool(h)
        logits = self.classifier(z)
        bag_loss = criterion(logits, target)

        n = h.shape[0]
        k = min(self.k_sample, max(1, n // 4))
        if n < 2:
            return bag_loss, logits

        label_idx = int(target.item())
        top_pos_idx = torch.topk(raw_scores, k=k, largest=True).indices
        top_neg_idx = torch.topk(raw_scores, k=k, largest=False).indices

        pos_feats = h[top_pos_idx]
        neg_feats = h[top_neg_idx]
        inst_feats = torch.cat([pos_feats, neg_feats], dim=0)
        inst_targets = torch.cat(
            [
                torch.ones(k, dtype=torch.long, device=h.device),
                torch.zeros(k, dtype=torch.long, device=h.device),
            ],
            dim=0,
        )

        # In-class clustering loss (positive vs negative evidence for true class)
        inst_losses = [self.instance_loss_fn(self.instance_classifiers[label_idx](inst_feats), inst_targets)]
        # Out-of-class suppression: top-attended instances should be negative for other classes
        out_targets = torch.zeros(k, dtype=torch.long, device=h.device)
        for cls_i in range(self.num_classes):
            if cls_i != label_idx:
                inst_losses.append(
                    self.instance_loss_fn(self.instance_classifiers[cls_i](pos_feats), out_targets)
                )

        inst_loss = torch.stack(inst_losses).mean()
        total_loss = self.bag_weight * bag_loss + (1.0 - self.bag_weight) * inst_loss
        return total_loss, logits


# ---------------------------------------------------------------------------
# 3. DTFD-MIL (Zhang et al., 2022)
# ---------------------------------------------------------------------------
class DTFDMIL(nn.Module):
    """Double-Tier Feature Distillation MIL using M pseudo-bags and AFS distillation."""

    def __init__(
        self,
        in_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.MIL_HIDDEN_DIM,
        attn_dim: int = config.MIL_ATTN_DIM,
        num_classes: int = len(config.CLASSES),
        dropout: float = config.MIL_DROPOUT,
        num_pseudo_bags: int = 4,
    ) -> None:
        super().__init__()
        self.num_pseudo_bags = num_pseudo_bags
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        # Tier-1: operates on each pseudo-bag
        self.tier1_pool = GatedAttentionPool(hidden_dim, attn_dim, dropout=dropout)
        self.tier1_classifier = nn.Linear(hidden_dim, num_classes)
        # Tier-2: aggregates M distilled pseudo-bag features
        self.tier2_pool = GatedAttentionPool(hidden_dim, attn_dim, dropout=dropout)
        self.tier2_classifier = nn.Linear(hidden_dim, num_classes)

    def _split_pseudo_bags(self, h: torch.Tensor) -> list[torch.Tensor]:
        n = h.shape[0]
        m = min(self.num_pseudo_bags, max(1, n))
        if self.training:
            perm = torch.randperm(n, device=h.device)
            h_ordered = h[perm]
        else:
            h_ordered = h
        return [chunk for chunk in torch.tensor_split(h_ordered, m, dim=0) if chunk.shape[0] > 0]

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.ndim == 3:
            bag = bag.squeeze(0)
        h = self.projector(bag)
        pseudo_bags = self._split_pseudo_bags(h)
        distilled = []
        for pb in pseudo_bags:
            z_pb, _, _ = self.tier1_pool(pb)
            distilled.append(z_pb)
        tier2_in = torch.cat(distilled, dim=0)  # [M, hidden_dim]
        z_slide, attn_tier2, _ = self.tier2_pool(tier2_in)
        return self.tier2_classifier(z_slide), attn_tier2

    def compute_loss(
        self, bag: torch.Tensor, target: torch.Tensor, criterion: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.ndim == 3:
            bag = bag.squeeze(0)
        h = self.projector(bag)
        pseudo_bags = self._split_pseudo_bags(h)

        tier1_logits_list = []
        distilled = []
        for pb in pseudo_bags:
            z_pb, _, _ = self.tier1_pool(pb)
            tier1_logits_list.append(self.tier1_classifier(z_pb))
            distilled.append(z_pb)

        tier1_logits = torch.cat(tier1_logits_list, dim=0)  # [M, C]
        tier1_targets = target.expand(tier1_logits.shape[0])
        loss_tier1 = criterion(tier1_logits, tier1_targets)

        tier2_in = torch.cat(distilled, dim=0)  # [M, hidden_dim]
        z_slide, _, _ = self.tier2_pool(tier2_in)
        logits_tier2 = self.tier2_classifier(z_slide)
        loss_tier2 = criterion(logits_tier2, target)

        return loss_tier1 + loss_tier2, logits_tier2


# ---------------------------------------------------------------------------
# 4. TransMIL (Shao et al., 2021) — Nystrom Attention + PPEG
# ---------------------------------------------------------------------------
class NystromSelfAttention(nn.Module):
    """O(N) Nystromformer Multi-Head Self-Attention with Newton-Schulz pseudoinverse (MPS/CUDA safe)."""

    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        num_landmarks: int = 64,
        pinv_iterations: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.residual_conv = nn.Conv2d(
            num_heads, num_heads, kernel_size=(3, 1), padding=(1, 0), groups=num_heads, bias=False
        )

    @staticmethod
    def _moore_penrose_iter_pinv(x: torch.Tensor, iters: int = 6) -> torch.Tensor:
        abs_x = torch.abs(x)
        col = abs_x.sum(dim=-1)
        row = abs_x.sum(dim=-2)
        denom = torch.clamp(col.max(dim=-1).values * row.max(dim=-1).values, min=1e-6)
        z = x.transpose(-1, -2) / denom.unsqueeze(-1).unsqueeze(-1)
        eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
        for _ in range(iters):
            xz = torch.matmul(x, z)
            z = 0.25 * torch.matmul(
                z,
                13.0 * eye
                - torch.matmul(
                    xz,
                    15.0 * eye - torch.matmul(xz, 7.0 * eye - xz),
                ),
            )
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, N, D]
        b, n, d = x.shape
        qkv = self.to_qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, N, H, Dh]
        q = q.transpose(1, 2) * self.scale  # [B, H, N, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        m = min(self.num_landmarks, n)
        if n <= m:
            attn = F.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1)
            out = torch.matmul(attn, v)
        else:
            # Pad to multiple of m for segment-mean landmark pooling
            rem = n % m
            if rem != 0:
                pad_len = m - rem
                q_pad = F.pad(q, (0, 0, 0, pad_len))
                k_pad = F.pad(k, (0, 0, 0, pad_len))
            else:
                q_pad, k_pad = q, k
            seg = q_pad.shape[2] // m
            q_land = q_pad.reshape(b, self.num_heads, m, seg, self.head_dim).mean(dim=3)
            k_land = k_pad.reshape(b, self.num_heads, m, seg, self.head_dim).mean(dim=3)

            sim1 = F.softmax(torch.matmul(q, k_land.transpose(-1, -2)), dim=-1)  # [B, H, N, m]
            sim2 = F.softmax(torch.matmul(q_land, k_land.transpose(-1, -2)), dim=-1)  # [B, H, m, m]
            sim3 = F.softmax(torch.matmul(q_land, k.transpose(-1, -2)), dim=-1)  # [B, H, m, N]

            sim2_inv = self._moore_penrose_iter_pinv(sim2, iters=self.pinv_iterations)
            out = torch.matmul(torch.matmul(sim1, sim2_inv), torch.matmul(sim3, v))

        # Depthwise residual conv on V as in Nystromformer / TransMIL
        out = out + self.residual_conv(v)
        out = out.transpose(1, 2).reshape(b, n, d)
        return self.to_out(out)


class PPEG(nn.Module):
    """Pyramid Positional Encoding Generator (multi-scale depthwise 2D convs)."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.proj3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim)
        self.proj5 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2, groups=dim)
        self.proj7 = nn.Conv2d(dim, dim, kernel_size=7, stride=1, padding=3, groups=dim)

    def forward(self, x: torch.Tensor, h_grid: int, w_grid: int) -> torch.Tensor:
        # x: [B, 1 + H*W, D]
        b, _, d = x.shape
        cls_token, feat_tokens = x[:, :1, :], x[:, 1:, :]
        cnn_feat = feat_tokens.transpose(1, 2).reshape(b, d, h_grid, w_grid)
        cnn_feat = cnn_feat + self.proj3(cnn_feat) + self.proj5(cnn_feat) + self.proj7(cnn_feat)
        feat_tokens = cnn_feat.flatten(2).transpose(1, 2)
        return torch.cat([cls_token, feat_tokens], dim=1)


class TransMIL(nn.Module):
    """TransMIL: Correlated MIL with Nystrom Attention + PPEG."""

    def __init__(
        self,
        in_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.MIL_HIDDEN_DIM,
        num_classes: int = len(config.CLASSES),
        dropout: float = config.MIL_DROPOUT,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn1 = NystromSelfAttention(dim=hidden_dim, num_heads=num_heads, dropout=dropout)
        self.ppeg = PPEG(dim=hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.attn2 = NystromSelfAttention(dim=hidden_dim, num_heads=num_heads, dropout=dropout)
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.ndim == 2:
            bag = bag.unsqueeze(0)
        h = self.projector(bag)  # [1, N, D]
        n = h.shape[1]
        h_grid = int(math.ceil(math.sqrt(n)))
        pad_len = h_grid * h_grid - n
        if pad_len > 0:
            # Cyclic wrap padding (official TransMIL strategy)
            repeats = (pad_len + n - 1) // n
            pad_tokens = h.repeat(1, repeats, 1)[:, :pad_len, :]
            h = torch.cat([h, pad_tokens], dim=1)

        cls = self.cls_token.expand(h.shape[0], -1, -1)
        x = torch.cat([cls, h], dim=1)  # [1, 1 + H*H, D]
        x = x + self.attn1(self.norm1(x))
        x = self.ppeg(x, h_grid, h_grid)
        x = x + self.attn2(self.norm2(x))
        cls_out = self.norm_out(x[:, 0, :])  # [1, D]
        logits = self.classifier(cls_out)
        # Proxy attention scores (cosine similarity of tokens to CLS) for uniform interface
        token_norms = F.normalize(x[0, 1 : 1 + n, :], dim=-1)
        cls_norm = F.normalize(cls_out[0], dim=-1)
        proxy_attn = F.softmax(torch.matmul(token_norms, cls_norm), dim=0)
        return logits, proxy_attn

    def compute_loss(
        self, bag: torch.Tensor, target: torch.Tensor, criterion: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = self.forward(bag)
        return criterion(logits, target), logits


# ---------------------------------------------------------------------------
# 5. MambaMIL (Yang et al., 2024) — SR-Mamba (CUDA mamba_ssm or MPS-safe SSM)
# ---------------------------------------------------------------------------
class _VectorizedSRMambaBlock(nn.Module):
    """MPS/CPU/CUDA-safe Sequence-Reordered Gated Multi-Scale State-Space Block.

    Approximates bidirectional/reordered selective state-space mixing in O(N) using
    input-dependent SiLU gating, multi-scale dilated causal/bidirectional depthwise
    convolutions, and a secondary sequence-reordered branch (as in SR-Mamba).
    """

    def __init__(self, dim: int = 512, expand: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        inner = dim * expand
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, inner * 2)
        # Multi-scale receptive fields emulating SSM exponential decay memory
        self.conv_s1 = nn.Conv1d(inner, inner, kernel_size=5, padding=2, groups=inner)
        self.conv_s2 = nn.Conv1d(inner, inner, kernel_size=5, padding=8, dilation=4, groups=inner)
        self.conv_s3 = nn.Conv1d(inner, inner, kernel_size=5, padding=32, dilation=16, groups=inner)
        self.reordered_conv = nn.Conv1d(inner, inner, kernel_size=5, padding=2, groups=inner)
        self.mix_gate = nn.Linear(inner, inner)
        self.out_proj = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, N, D]
        h = self.norm(x)
        u, gate = self.in_proj(h).chunk(2, dim=-1)  # each [1, N, inner]
        u_t = u.transpose(1, 2)  # [1, inner, N]

        # Primary multi-scale state mixing
        s_primary = (self.conv_s1(u_t) + self.conv_s2(u_t) + self.conv_s3(u_t)) / 3.0

        # Sequence Reordering branch (SR-Mamba: transpose 2D grid order to capture orthogonal axis)
        n = u_t.shape[-1]
        side = int(math.ceil(math.sqrt(n)))
        pad = side * side - n
        if pad > 0:
            u_sq = F.pad(u_t, (0, pad))
        else:
            u_sq = u_t
        u_reordered = u_sq.reshape(1, -1, side, side).transpose(2, 3).reshape(1, -1, side * side)
        s_reordered = self.reordered_conv(u_reordered)
        s_reordered = (
            s_reordered.reshape(1, -1, side, side).transpose(2, 3).reshape(1, -1, side * side)[..., :n]
        )

        fused = (s_primary + s_reordered).transpose(1, 2)  # [1, N, inner]
        selective = torch.sigmoid(self.mix_gate(fused)) * F.silu(fused)
        out = selective * F.silu(gate)
        return x + self.out_proj(out)


class MambaMIL(nn.Module):
    """MambaMIL with Sequence Reordering (SR-Mamba) + Gated Attention Aggregation."""

    def __init__(
        self,
        in_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.MIL_HIDDEN_DIM,
        attn_dim: int = config.MIL_ATTN_DIM,
        num_classes: int = len(config.CLASSES),
        dropout: float = config.MIL_DROPOUT,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Use official mamba_ssm if running on CUDA and installed; otherwise vectorized SR-SSM
        use_cuda_mamba = False
        mamba_cls = None
        if config.DEVICE == "cuda":
            try:
                from mamba_ssm import Mamba  # type: ignore[import-not-found]

                mamba_cls = Mamba
                use_cuda_mamba = True
            except Exception:
                use_cuda_mamba = False

        self.using_official_cuda_mamba = use_cuda_mamba
        if use_cuda_mamba and mamba_cls is not None:
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.LayerNorm(hidden_dim),
                        mamba_cls(d_model=hidden_dim, d_state=16, d_conv=4, expand=2),
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            self.blocks = nn.ModuleList(
                [_VectorizedSRMambaBlock(dim=hidden_dim, expand=2, dropout=dropout) for _ in range(num_layers)]
            )

        self.norm_out = nn.LayerNorm(hidden_dim)
        self.pool = GatedAttentionPool(hidden_dim, attn_dim, dropout=dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if bag.ndim == 2:
            bag = bag.unsqueeze(0)
        x = self.projector(bag)
        for blk in self.blocks:
            if self.using_official_cuda_mamba:
                x = x + blk(x)
            else:
                x = blk(x)
        x = self.norm_out(x).squeeze(0)  # [N, D]
        z, attn, _ = self.pool(x)
        return self.classifier(z), attn

    def compute_loss(
        self, bag: torch.Tensor, target: torch.Tensor, criterion: nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = self.forward(bag)
        return criterion(logits, target), logits


def build_mil_model(
    family: ModelFamily,
    in_dim: int = config.FEATURE_DIM,
    hidden_dim: int = config.MIL_HIDDEN_DIM,
    attn_dim: int = config.MIL_ATTN_DIM,
    num_classes: int = len(config.CLASSES),
    dropout: float = config.MIL_DROPOUT,
) -> nn.Module:
    """Factory returning any of the 5 MIL model families with unified interface."""
    if family == "abmil":
        return GatedABMIL(in_dim, hidden_dim, attn_dim, num_classes, dropout)
    if family == "clam_sb":
        return CLAMSingleBranch(in_dim, hidden_dim, attn_dim, num_classes, dropout)
    if family == "dtfd":
        return DTFDMIL(in_dim, hidden_dim, attn_dim, num_classes, dropout)
    if family == "transmil":
        return TransMIL(in_dim, hidden_dim, num_classes, dropout)
    if family == "mambamil":
        return MambaMIL(in_dim, hidden_dim, attn_dim, num_classes, dropout)
    raise ValueError(f"Unknown MIL family: {family}")
