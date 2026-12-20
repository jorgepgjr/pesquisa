"""Official ViT Foundation Model encoders for Computational Pathology WSI extraction.

Supports the 4 frozen, leak-free pathology Foundation Models selected for the study:
  - `uni`:         MahmoodLab/UNI        (ViT-L/16, 307M, 1024-d [CLS], ImageNet norm)
  - `uni2_h`:      MahmoodLab/UNI2-h     (ViT-H/14 + 8 reg, 681M, 1536-d [CLS], ImageNet norm)
  - `virchow2`:    paige-ai/Virchow2     (ViT-H/14 + 4 reg, 632M, 2560-d [CLS || mean_patch], ImageNet norm)
  - `h_optimus_1`: bioptimus/H-optimus-1 (ViT-g/14, 1.1B, 1536-d [CLS], H&E-specific norm)

All models expect 224x224 RGB patches at 20x (0.50 um/px). Normalization is performed
directly on GPU from uint8 tensors to avoid redundant CPU preprocessing across FMs.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Sequence

import timm
import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
H_OPTIMUS_MEAN = (0.707223, 0.578729, 0.703617)
H_OPTIMUS_STD = (0.211883, 0.230117, 0.177517)


@dataclass(frozen=True)
class FMSpec:
    """Official model configuration and preprocessing metadata for a Foundation Model."""

    name: str
    hf_repo: str
    embed_dim: int
    patch_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    default_batch_size: int
    amp_dtype: str  # "float16" or "bfloat16"
    description: str


FM_REGISTRY: dict[str, FMSpec] = {
    "uni": FMSpec(
        name="uni",
        hf_repo="MahmoodLab/UNI",
        embed_dim=1024,
        patch_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        default_batch_size=256,
        amp_dtype="float16",
        description="UNI (ViT-L/16, 307M, 1024-d [CLS], 20x)",
    ),
    "uni2_h": FMSpec(
        name="uni2_h",
        hf_repo="MahmoodLab/UNI2-h",
        embed_dim=1536,
        patch_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        default_batch_size=128,
        amp_dtype="bfloat16",
        description="UNI2-h (ViT-H/14 + 8 reg, 681M, 1536-d [CLS], multi-scale)",
    ),
    "virchow2": FMSpec(
        name="virchow2",
        hf_repo="paige-ai/Virchow2",
        embed_dim=2560,
        patch_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        default_batch_size=128,
        amp_dtype="float16",
        description="Virchow2 (ViT-H/14 + 4 reg, 632M, 2560-d [CLS || mean_patch], multi-scale)",
    ),
    "h_optimus_1": FMSpec(
        name="h_optimus_1",
        hf_repo="bioptimus/H-optimus-1",
        embed_dim=1536,
        patch_size=224,
        mean=H_OPTIMUS_MEAN,
        std=H_OPTIMUS_STD,
        default_batch_size=96,
        amp_dtype="float16",
        description="H-Optimus-1 (ViT-g/14, 1.1B, 1536-d [CLS], 20x, H&E norm)",
    ),
}

ALL_FM_NAMES: tuple[str, ...] = tuple(FM_REGISTRY.keys())


def _resolve_amp_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if dtype_name == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _build_timm_backbone(fm_name: str) -> nn.Module:
    """Instantiate exact official timm model matching each Hugging Face model card."""
    if fm_name == "uni":
        return timm.create_model(
            "hf-hub:MahmoodLab/uni",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=True,
        )

    if fm_name == "uni2_h":
        timm_kwargs = {
            "img_size": 224,
            "patch_size": 14,
            "depth": 24,
            "num_heads": 24,
            "init_values": 1e-5,
            "embed_dim": 1536,
            "mlp_ratio": 2.66667 * 2,
            "num_classes": 0,
            "no_embed_class": True,
            "mlp_layer": timm.layers.SwiGLUPacked,
            "act_layer": nn.SiLU,
            "reg_tokens": 8,
            "dynamic_img_size": True,
        }
        return timm.create_model(
            "hf-hub:MahmoodLab/UNI2-h",
            pretrained=True,
            **timm_kwargs,
        )

    if fm_name == "virchow2":
        return timm.create_model(
            "hf-hub:paige-ai/Virchow2",
            pretrained=True,
            mlp_layer=timm.layers.SwiGLUPacked,
            act_layer=nn.SiLU,
        )

    if fm_name == "h_optimus_1":
        return timm.create_model(
            "hf-hub:bioptimus/H-optimus-1",
            pretrained=True,
            init_values=1e-5,
            dynamic_img_size=False,
        )

    raise ValueError(f"Unknown Foundation Model: {fm_name}. Choices: {list(FM_REGISTRY.keys())}")


class FoundationModelEncoder(nn.Module):
    """Frozen ViT Foundation Model wrapper with GPU normalization & mixed-precision inference."""

    def __init__(
        self,
        fm_name: str,
        device: str = "cuda",
        batch_size: int | None = None,
    ) -> None:
        super().__init__()
        if fm_name not in FM_REGISTRY:
            raise ValueError(f"Unsupported FM '{fm_name}'. Valid: {list(FM_REGISTRY.keys())}")

        self.spec = FM_REGISTRY[fm_name]
        self.device = torch.device(device)
        self.batch_size = batch_size or self.spec.default_batch_size
        self.amp_dtype = _resolve_amp_dtype(self.spec.amp_dtype, self.device)

        self.model = _build_timm_backbone(fm_name)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.to(self.device)

        mean = torch.tensor(self.spec.mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.spec.std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.register_buffer("_mean", mean, persistent=False)
        self.register_buffer("_std", std, persistent=False)

    def _pool_output(self, out: torch.Tensor) -> torch.Tensor:
        if self.spec.name == "virchow2":
            # Official Virchow2 output: [B, 261, 1280] -> token 0 = CLS, tokens 1..4 = registers, 5.. = patches
            class_token = out[:, 0]
            patch_tokens = out[:, 5:]
            return torch.cat([class_token, patch_tokens.mean(dim=1)], dim=-1)
        return out

    @torch.inference_mode()
    def encode_uint8_nhwc(
        self,
        patches_nhwc: torch.Tensor,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Encode uint8 RGB patches [N, 224, 224, 3] (CPU) -> [N, D] (CPU, out_dtype).

        Splits internally by `self.batch_size`, normalizes directly on GPU, runs mixed-precision
        forward pass, verifies finite outputs, and returns a contiguous CPU tensor.
        """
        n = int(patches_nhwc.shape[0])
        if n == 0:
            return torch.empty((0, self.spec.embed_dim), dtype=out_dtype)

        chunks: list[torch.Tensor] = []
        use_amp = self.device.type == "cuda"

        for start in range(0, n, self.batch_size):
            end = min(n, start + self.batch_size)
            # Transfer compact uint8 [B, H, W, 3] -> GPU -> float32 [B, 3, H, W] in [0, 1]
            batch = patches_nhwc[start:end].to(self.device, non_blocking=(self.device.type == "cuda"))
            x = batch.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32).div_(255.0)
            x.sub_(self._mean).div_(self._std)

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    raw_out = self.model(x)
            else:
                raw_out = self.model(x)

            emb = self._pool_output(raw_out).float()
            if not torch.isfinite(emb).all():
                raise RuntimeError(
                    f"Non-finite (NaN/Inf) embeddings detected from {self.spec.name} "
                    f"on batch [{start}:{end}]"
                )
            chunks.append(emb.to(dtype=out_dtype).cpu())

        result = torch.cat(chunks, dim=0)
        if result.shape != (n, self.spec.embed_dim):
            raise RuntimeError(
                f"Unexpected embedding shape from {self.spec.name}: "
                f"got {tuple(result.shape)}, expected ({n}, {self.spec.embed_dim})"
            )
        return result

    def unload(self) -> None:
        """Move model off GPU and clear CUDA cache."""
        self.to("cpu")
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_fm_encoders(
    fm_names: Sequence[str],
    device: str = "cuda",
    batch_size_override: int | None = None,
) -> dict[str, FoundationModelEncoder]:
    """Load multiple Foundation Models onto GPU (all 4 fit simultaneously on 24 GB VRAM)."""
    hf_home = os.environ.get("HF_HOME", "~/.cache/huggingface")
    encoders: dict[str, FoundationModelEncoder] = {}
    for name in fm_names:
        spec = FM_REGISTRY[name]
        print(f"[FM] Loading {spec.description} (HF_HOME={hf_home})...", flush=True)
        encoders[name] = FoundationModelEncoder(
            fm_name=name,
            device=device,
            batch_size=batch_size_override,
        )
        if torch.cuda.is_available() and device.startswith("cuda"):
            alloc_gb = torch.cuda.memory_allocated() / (1024**3)
            print(f"     -> Ready on {device} | embed_dim={spec.embed_dim} | VRAM allocated={alloc_gb:.2f} GB", flush=True)
    return encoders
