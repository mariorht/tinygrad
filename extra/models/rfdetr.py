"""Native RF-DETR (Real-Time DETR) implementation in tinygrad.

Architecture (inference):
  - Windowed DINOv2 ViT backbone (with optional register tokens)
  - MultiScaleProjector (C2f + channel LayerNorm)
  - Sine positional encoding
  - Two-stage deformable DETR transformer decoder (lite reference point refinement,
    bbox reparameterization, Group-DETR weights, inference uses group 0)
  - Classification and box (MLP) heads

Weights are loaded from the official HuggingFace safetensors exports
(``Roboflow/rf-detr-{nano,small,medium,large}``), which use the exact module names of
the RF-DETR reference implementation, so ``load_state_dict`` maps 1:1 (465 tensors
for nano).

Supported here: RF-DETR detection variants Nano / Small / Medium / Large and RF-DETR-Seg
Nano / Small / Medium / Large / XLarge / 2XLarge at their native resolutions, unpadded
inference batches, P4 projector, and the instance segmentation head (ConvNeXt depthwise
blocks + query MLP + mask projection) with mask postprocessing. Not implemented yet:
other resolutions (positional grid interpolation), P3/P5 projector scales,
Base/Large-Deprecated (patch 14), keypoint heads, training.

Reference: https://github.com/roboflow/rf-detr (Apache-2.0)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tinygrad import Tensor, dtypes
from tinygrad.helpers import fetch
from tinygrad.nn import Conv2d, Embedding, LayerNorm, Linear
from tinygrad.nn.state import load_state_dict, safe_load

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RFDETRConfig:
  name: str = "rf-detr-nano"
  encoder: str = "dinov2_windowed_small"
  hidden_size: int = 384          # DINOv2 width
  vit_depth: int = 12
  vit_heads: int = 6
  patch_size: int = 16
  num_windows: int = 2
  out_feature_indexes: tuple[int, ...] = (3, 6, 9, 12)
  num_register_tokens: int = 0
  resolution: int = 384
  positional_encoding_size: int = 24
  # projector
  hidden_dim: int = 256
  projector_scale: tuple[str, ...] = ("P4",)
  projector_blocks: int = 3
  # transformer / heads
  dec_layers: int = 2
  dim_feedforward: int = 2048
  sa_nheads: int = 8
  ca_nheads: int = 16
  dec_n_points: int = 2
  num_queries: int = 300
  num_select: int = 300
  num_classes: int = 90                 # outputs are num_classes + 1 (COCO 91)
  group_detr: int = 13
  two_stage: bool = True
  lite_refpoint_refine: bool = True
  bbox_reparam: bool = True
  decoder_norm_type: str = "LN"
  layer_eps: float = 1e-6               # DINOv2 / projector LayerNorm
  # segmentation head (RF-DETR-Seg)
  segmentation_head: bool = False
  mask_downsample_ratio: int = 4
  seg_blocks: int | None = None         # defaults to dec_layers like the reference head

  @property
  def num_output_classes(self) -> int: return self.num_classes + 1

  @property
  def window_block_indexes(self) -> list[int]:
    # complement of out_feature_indexes in [0, out_feature_indexes[-1]]
    return sorted(set(range(self.out_feature_indexes[-1] + 1)) - set(self.out_feature_indexes))

  @property
  def weight_url(self) -> str: return MODEL_URLS[self.name]

# Apache-2.0 RF-DETR checkpoints exported to safetensors by Roboflow on HuggingFace.
# All four share the windowed DINOv2-S backbone (384, patch 16, 2 windows) and differ in
# input resolution / positional grid / decoder depth.
NANO_CONFIG = RFDETRConfig()
SMALL_CONFIG = RFDETRConfig(name="rf-detr-small", resolution=512, positional_encoding_size=32, dec_layers=3)
MEDIUM_CONFIG = RFDETRConfig(name="rf-detr-medium", resolution=576, positional_encoding_size=36, dec_layers=4)
LARGE_CONFIG = RFDETRConfig(name="rf-detr-large", resolution=704, positional_encoding_size=44, dec_layers=4)
SEG_NANO_CONFIG = RFDETRConfig(
  name="rf-detr-seg-nano", patch_size=12, num_windows=1, resolution=312, positional_encoding_size=26,
  dec_layers=4, num_queries=100, num_select=100, segmentation_head=True)
SEG_SMALL_CONFIG = RFDETRConfig(
  name="rf-detr-seg-small", patch_size=12, num_windows=2, resolution=384, positional_encoding_size=32,
  dec_layers=4, num_queries=100, num_select=100, segmentation_head=True)
SEG_MEDIUM_CONFIG = RFDETRConfig(
  name="rf-detr-seg-medium", patch_size=12, num_windows=2, resolution=432, positional_encoding_size=36,
  dec_layers=5, num_queries=200, num_select=200, segmentation_head=True)
# HF published Seg-Large checkpoint uses 300 queries (its refpoint_embed has 3900 = 300*13 rows).
SEG_LARGE_CONFIG = RFDETRConfig(
  name="rf-detr-seg-large", patch_size=12, num_windows=2, resolution=504, positional_encoding_size=42,
  dec_layers=5, num_queries=300, num_select=300, segmentation_head=True)
SEG_XLARGE_CONFIG = RFDETRConfig(
  name="rf-detr-seg-xlarge", patch_size=12, num_windows=2, resolution=624, positional_encoding_size=52,
  dec_layers=6, num_queries=300, num_select=300, segmentation_head=True)
SEG_2XLARGE_CONFIG = RFDETRConfig(
  name="rf-detr-seg-2xlarge", patch_size=12, num_windows=2, resolution=768, positional_encoding_size=64,
  dec_layers=6, num_queries=300, num_select=300, segmentation_head=True)
CONFIGS = {
  "rf-detr-nano": NANO_CONFIG, "rf-detr-small": SMALL_CONFIG, "rf-detr-medium": MEDIUM_CONFIG, "rf-detr-large": LARGE_CONFIG,
  "rf-detr-seg-nano": SEG_NANO_CONFIG, "rf-detr-seg-small": SEG_SMALL_CONFIG, "rf-detr-seg-medium": SEG_MEDIUM_CONFIG,
  "rf-detr-seg-large": SEG_LARGE_CONFIG, "rf-detr-seg-xlarge": SEG_XLARGE_CONFIG, "rf-detr-seg-2xlarge": SEG_2XLARGE_CONFIG,
}

MODEL_URLS = {
  "rf-detr-nano": "https://huggingface.co/Roboflow/rf-detr-nano/resolve/main/model.safetensors",
  "rf-detr-small": "https://huggingface.co/Roboflow/rf-detr-small/resolve/main/model.safetensors",
  "rf-detr-medium": "https://huggingface.co/Roboflow/rf-detr-medium/resolve/main/model.safetensors",
  "rf-detr-large": "https://huggingface.co/Roboflow/rf-detr-large/resolve/main/model.safetensors",
  "rf-detr-seg-nano": "https://huggingface.co/Roboflow/rf-detr-seg-nano/resolve/main/model.safetensors",
  "rf-detr-seg-small": "https://huggingface.co/Roboflow/rf-detr-seg-small/resolve/main/model.safetensors",
  "rf-detr-seg-medium": "https://huggingface.co/Roboflow/rf-detr-seg-medium/resolve/main/model.safetensors",
  "rf-detr-seg-large": "https://huggingface.co/Roboflow/rf-detr-seg-large/resolve/main/model.safetensors",
  "rf-detr-seg-xlarge": "https://huggingface.co/Roboflow/rf-detr-seg-xlarge/resolve/main/model.safetensors",
  # HF repo name uses xxlarge for the 2XLarge checkpoint.
  "rf-detr-seg-2xlarge": "https://huggingface.co/Roboflow/rf-detr-seg-xxlarge/resolve/main/model.safetensors",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sine_frequencies(dim:int, temperature:float=10000.0) -> Tensor:
  # matches torch: (10000 ** (2 * (arange(dim) // 2) / dim))
  d = np.arange(dim, dtype=np.float32) // 2
  freqs = np.power(np.float32(temperature), (2.0 * d / np.float32(dim)).astype(np.float32)).astype(np.float32)
  return Tensor(freqs)

class MLP:
  """Linear stack with ReLU between layers (RF-DETR `models.math.MLP`)."""
  def __init__(self, input_dim:int, hidden_dim:int, output_dim:int, num_layers:int):
    self.num_layers = num_layers
    h = [hidden_dim] * (num_layers - 1)
    self.layers = [Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])]

  def __call__(self, x:Tensor) -> Tensor:
    for i, layer in enumerate(self.layers): x = layer(x).relu() if i < self.num_layers - 1 else layer(x)
    return x

class ChannelLayerNorm:
  """LayerNorm over the channel axis of an NCHW tensor (eps=1e-6)."""
  def __init__(self, num_channels:int, eps:float=1e-6):
    self.weight = Tensor.ones(num_channels)
    self.bias = Tensor.zeros(num_channels)
    self.eps = eps

  def __call__(self, x:Tensor) -> Tensor:
    y = x.permute(0, 2, 3, 1).layernorm(axis=-1, eps=self.eps)
    return (y * self.weight + self.bias).permute(0, 3, 1, 2)

def _meshgrid_ij(width:int, height:int) -> tuple[Tensor, Tensor]:
  ys = Tensor.arange(height, dtype=dtypes.float32)
  xs = Tensor.arange(width, dtype=dtypes.float32)
  grid_y = ys.reshape(height, 1).expand(height, width)
  grid_x = xs.reshape(1, width).expand(height, width)
  return grid_y, grid_x

# ---------------------------------------------------------------------------
# Bilinear grid_sample (padding_mode="zeros", align_corners=False)
# ---------------------------------------------------------------------------
def bilinear_grid_sample(x:Tensor, grid:Tensor, align_corners:bool=False) -> Tensor:
  """Sample ``x`` (N,C,H,W) at normalized ``grid`` (N,Hg,Wg,2) in [-1,1]; zeros outside."""
  N, C, H, W = x.shape
  Hg, Wg = grid.shape[1], grid.shape[2]
  gx, gy = grid[..., 0], grid[..., 1]
  if align_corners:
    ix = (gx + 1) * (W - 1) / 2
    iy = (gy + 1) * (H - 1) / 2
  else:
    ix = ((gx + 1) * W - 1) / 2
    iy = ((gy + 1) * H - 1) / 2

  ix0f, iy0f = ix.floor(), iy.floor()
  ix1f, iy1f = ix0f + 1, iy0f + 1
  wx1 = ix - ix0f
  wy1 = iy - iy0f
  wx0 = 1 - wx1
  wy0 = 1 - wy1
  ix0, iy0 = ix0f.cast(dtypes.int32), iy0f.cast(dtypes.int32)
  ix1, iy1 = ix1f.cast(dtypes.int32), iy1f.cast(dtypes.int32)

  flat = x.reshape(N, C, H * W)
  def corner(ixi:Tensor, iyi:Tensor) -> Tensor:
    valid = (ixi >= 0) & (ixi < W) & (iyi >= 0) & (iyi < H)
    idx = (iyi.clamp(0, H - 1) * W + ixi.clamp(0, W - 1)).reshape(N, 1, Hg * Wg).expand(N, C, Hg * Wg)
    vals = flat.gather(2, idx)
    return valid.reshape(N, 1, Hg * Wg).where(vals, 0).reshape(N, C, Hg, Wg)

  v00, v01 = corner(ix0, iy0), corner(ix1, iy0)
  v10, v11 = corner(ix0, iy1), corner(ix1, iy1)
  out = wy0.unsqueeze(1) * (wx0.unsqueeze(1) * v00 + wx1.unsqueeze(1) * v01) + \
        wy1.unsqueeze(1) * (wx0.unsqueeze(1) * v10 + wx1.unsqueeze(1) * v11)
  return out.cast(x.dtype)

# ---------------------------------------------------------------------------
# Windowed DINOv2 backbone
# ---------------------------------------------------------------------------
class PatchEmbeddings:
  def __init__(self, num_channels:int, hidden_size:int, patch_size:int):
    self.projection = Conv2d(num_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

  def __call__(self, pixel_values:Tensor) -> Tensor:
    # B,C,H,W -> B,num_patches,hidden
    return self.projection(pixel_values).flatten(2).transpose(1, 2)

class WindowedDinov2Embeddings:
  def __init__(self, cfg:RFDETRConfig):
    self.cfg = cfg
    num_patches = (cfg.resolution // cfg.patch_size) ** 2
    self.cls_token = Tensor.zeros(1, 1, cfg.hidden_size)
    self.mask_token = Tensor.zeros(1, cfg.hidden_size)
    if cfg.num_register_tokens > 0: self.register_tokens = Tensor.zeros(1, cfg.num_register_tokens, cfg.hidden_size)
    self.patch_embeddings = PatchEmbeddings(3, cfg.hidden_size, cfg.patch_size)
    self.position_embeddings = Tensor.zeros(1, num_patches + 1, cfg.hidden_size)

  def __call__(self, pixel_values:Tensor) -> Tensor:
    cfg = self.cfg
    B, _, H, W = pixel_values.shape
    divisor = cfg.patch_size * cfg.num_windows
    assert H % divisor == 0 and W % divisor == 0, f"input {H}x{W} not divisible by patch_size*num_windows={divisor}"
    num_h, num_w = H // cfg.patch_size, W // cfg.patch_size
    assert (num_h, num_w) == (cfg.positional_encoding_size, cfg.positional_encoding_size), \
      f"only native positional grid {cfg.positional_encoding_size} supported for now, got {(num_h, num_w)}"

    x = self.patch_embeddings(pixel_values)                              # B, N, C
    cls_tokens = self.cls_token.expand(B, 1, cfg.hidden_size)
    x = cls_tokens.cat(x, dim=1) + self.position_embeddings              # B, 1+N, C
    nw = cfg.num_windows
    if nw > 1:
      hp, wp = num_h // nw, num_w // nw
      cls_with_pos = x[:, :1]
      pix = x[:, 1:].reshape(B, num_h, num_w, cfg.hidden_size)
      # mirrors reference view/permute/reshape exactly
      pix = pix.reshape(B * nw, hp, nw, wp, cfg.hidden_size).permute(0, 2, 1, 3, 4).reshape(B * nw * nw, hp * wp, cfg.hidden_size)
      cls_with_pos = cls_with_pos.unsqueeze(1).expand(B, nw * nw, 1, cfg.hidden_size).reshape(B * nw * nw, 1, cfg.hidden_size)
      x = cls_with_pos.cat(pix, dim=1)
    if cfg.num_register_tokens > 0:
      reg = self.register_tokens.expand(x.shape[0], cfg.num_register_tokens, cfg.hidden_size)
      x = x[:, :1].cat(reg, dim=1).cat(x[:, 1:], dim=1)
    return x

class Dinov2SelfAttention:
  def __init__(self, hidden_size:int, num_heads:int):
    self.num_heads, self.head_dim = num_heads, hidden_size // num_heads
    self.query = Linear(hidden_size, hidden_size, bias=True)
    self.key = Linear(hidden_size, hidden_size, bias=True)
    self.value = Linear(hidden_size, hidden_size, bias=True)

  def __call__(self, x:Tensor) -> Tensor:
    B, N, C = x.shape
    q = self.query(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    k = self.key(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    v = self.value(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    out = attn.softmax(axis=-1) @ v
    return out.permute(0, 2, 1, 3).reshape(B, N, C)

class Dinov2SelfOutput:
  def __init__(self, hidden_size:int): self.dense = Linear(hidden_size, hidden_size, bias=True)
  def __call__(self, x:Tensor) -> Tensor: return self.dense(x)

class Dinov2Attention:
  def __init__(self, hidden_size:int, num_heads:int):
    self.attention = Dinov2SelfAttention(hidden_size, num_heads)
    self.output = Dinov2SelfOutput(hidden_size)
  def __call__(self, x:Tensor) -> Tensor: return self.output(self.attention(x))

class Dinov2MLP:
  def __init__(self, hidden_size:int, mlp_ratio:int=4):
    self.fc1 = Linear(hidden_size, hidden_size * mlp_ratio, bias=True)
    self.fc2 = Linear(hidden_size * mlp_ratio, hidden_size, bias=True)
  def __call__(self, x:Tensor) -> Tensor: return self.fc2(self.fc1(x).gelu(approximate="none"))

class LayerScale:
  def __init__(self, hidden_size:int): self.lambda1 = Tensor.ones(hidden_size)
  def __call__(self, x:Tensor) -> Tensor: return x * self.lambda1

class WindowedDinov2Layer:
  def __init__(self, cfg:RFDETRConfig):
    self.num_windows = cfg.num_windows
    self.norm1 = LayerNorm(cfg.hidden_size, eps=cfg.layer_eps)
    self.attention = Dinov2Attention(cfg.hidden_size, cfg.vit_heads)
    self.layer_scale1 = LayerScale(cfg.hidden_size)
    self.norm2 = LayerNorm(cfg.hidden_size, eps=cfg.layer_eps)
    self.mlp = Dinov2MLP(cfg.hidden_size)
    self.layer_scale2 = LayerScale(cfg.hidden_size)

  def __call__(self, hidden_states:Tensor, run_full_attention:bool) -> Tensor:
    shortcut = hidden_states
    nw2 = self.num_windows ** 2
    if run_full_attention:
      bw, t, c = hidden_states.shape
      hidden_states = hidden_states.reshape(bw // nw2, nw2 * t, c)
    attn = self.attention(self.norm1(hidden_states))
    if run_full_attention:
      bw, t, c = hidden_states.shape
      attn = attn.reshape(bw * nw2, t // nw2, c)
    hidden_states = self.layer_scale1(attn) + shortcut
    out = self.layer_scale2(self.mlp(self.norm2(hidden_states)))
    return out + hidden_states

class WindowedDinov2Encoder:
  def __init__(self, cfg:RFDETRConfig):
    self.cfg = cfg
    self.layer = [WindowedDinov2Layer(cfg) for _ in range(cfg.vit_depth)]

  def __call__(self, hidden_states:Tensor, layernorm:LayerNorm) -> list[Tensor]:
    cfg = self.cfg
    nw = cfg.num_windows
    B = hidden_states.shape[0] // (nw * nw)
    num_h, num_w = cfg.resolution // cfg.patch_size, cfg.resolution // cfg.patch_size
    window_blocks = cfg.window_block_indexes
    wanted = set(cfg.out_feature_indexes)
    feats: list[Tensor] = []
    for i, layer in enumerate(self.layer):
      hidden_states = layer(hidden_states, run_full_attention=(i not in window_blocks))
      if (i + 1) in wanted:
        x = layernorm(hidden_states)[:, cfg.num_register_tokens + 1:]
        if nw > 1:
          hp, wp = num_h // nw, num_w // nw
          bw, tokens, c = x.shape
          x = x.reshape(bw // (nw * nw), nw * nw * tokens, c)
          x = x.reshape((bw // (nw * nw)) * nw, nw, hp, wp, c).permute(0, 2, 1, 3, 4)
        x = x.reshape(B, num_h, num_w, cfg.hidden_size).permute(0, 3, 1, 2)
        feats.append(x)
    return feats

class Dinov2BackboneModel:
  """Mirrors the reference `backbone.0.encoder.encoder` module tree (for state dict keys)."""
  def __init__(self, cfg:RFDETRConfig):
    self.cfg = cfg
    self.embeddings = WindowedDinov2Embeddings(cfg)
    self.encoder = WindowedDinov2Encoder(cfg)
    self.layernorm = LayerNorm(cfg.hidden_size, eps=cfg.layer_eps)

  def __call__(self, pixel_values:Tensor) -> list[Tensor]:
    x = self.embeddings(pixel_values)
    return self.encoder(x, self.layernorm)

class DinoV2Encoder:
  """Mirrors `backbone.0.encoder`."""
  def __init__(self, cfg:RFDETRConfig):
    self.cfg = cfg
    self.encoder = Dinov2BackboneModel(cfg)
    self._out_feature_channels = [cfg.hidden_size] * len(cfg.out_feature_indexes)

  def __call__(self, x:Tensor) -> list[Tensor]:
    return self.encoder(x)

# ---------------------------------------------------------------------------
# Projector (C2f with channel LayerNorm)
# ---------------------------------------------------------------------------
class ConvX:
  def __init__(self, c1:int, c2:int, kernel_size:int=3, stride:int=1, act:str="relu", layer_norm:bool=True):
    pad = kernel_size // 2
    self.conv = Conv2d(c1, c2, kernel_size, stride=stride, padding=pad, bias=False)
    self.bn = ChannelLayerNorm(c2, eps=1e-6) if layer_norm else None
    self.act = act

  def __call__(self, x:Tensor) -> Tensor:
    out = self.conv(x)
    if self.bn is not None: out = self.bn(out)
    if self.act == "silu": return out.silu()
    if self.act == "relu": return out.relu()
    raise ValueError(f"unsupported activation {self.act}")

class Bottleneck:
  def __init__(self, c1:int, c2:int, shortcut:bool=True, e:float=1.0, act:str="silu", layer_norm:bool=True):
    c_ = int(c2 * e)
    self.cv1 = ConvX(c1, c_, 3, 1, act=act, layer_norm=layer_norm)
    self.cv2 = ConvX(c_, c2, 3, 1, act=act, layer_norm=layer_norm)
    self.add = shortcut and c1 == c2

  def __call__(self, x:Tensor) -> Tensor:
    out = self.cv2(self.cv1(x))
    return x + out if self.add else out

class C2f:
  def __init__(self, c1:int, c2:int, n:int=1, shortcut:bool=False, e:float=0.5, act:str="silu", layer_norm:bool=True):
    self.c = int(c2 * e)
    self.cv1 = ConvX(c1, 2 * self.c, 1, 1, act=act, layer_norm=layer_norm)
    self.cv2 = ConvX((2 + n) * self.c, c2, 1, 1, act=act, layer_norm=layer_norm)
    self.m = [Bottleneck(self.c, self.c, shortcut, e=1.0, act=act, layer_norm=layer_norm) for _ in range(n)]

  def __call__(self, x:Tensor) -> Tensor:
    y = self.cv1(x)
    outs = [y[:, :self.c], y[:, self.c:]]
    for m in self.m: outs.append(m(outs[-1]))
    return self.cv2(Tensor.cat(*outs, dim=1))

class MultiScaleProjector:
  def __init__(self, in_channels:list[int], out_channels:int, scale_factors:list[float], num_blocks:int=3, layer_norm:bool=True):
    assert all(sf == 1.0 for sf in scale_factors), "only P4 (scale factor 1.0) projector supported for now"
    self.scale_factors = scale_factors
    self.stages = []
    for sf in scale_factors:
      in_dim = int(sum(in_ch // max(1, sf) for in_ch in in_channels))
      self.stages.append([C2f(in_dim, out_channels, num_blocks, layer_norm=layer_norm), ChannelLayerNorm(out_channels, eps=1e-6)])

  def __call__(self, xs:list[Tensor]) -> list[Tensor]:
    assert len(self.stages) == 1
    feat = xs[0] if len(xs) == 1 else xs[0].cat(*xs[1:], dim=1)
    return [self.stages[0][1](self.stages[0][0](feat))]

class Backbone:
  """Mirrors `backbone.0`."""
  def __init__(self, cfg:RFDETRConfig):
    self.cfg = cfg
    self.encoder = DinoV2Encoder(cfg)
    scale_map = {"P3": 2.0, "P4": 1.0, "P5": 0.5}
    scale_factors = [scale_map[s] for s in cfg.projector_scale]
    self.projector = MultiScaleProjector([cfg.hidden_size] * len(cfg.out_feature_indexes), cfg.hidden_dim,
                                         scale_factors, cfg.projector_blocks, layer_norm=True)

  def __call__(self, x:Tensor) -> list[Tensor]:
    raw_feats = self.encoder(x)
    return self.projector(raw_feats)

# ---------------------------------------------------------------------------
# Positional encodings
# ---------------------------------------------------------------------------
def position_embedding_sine(height:int, width:int, num_pos_feats:int=128, temperature:float=10000.0,
                            normalize:bool=True, scale:float=2 * math.pi) -> Tensor:
  """Sinusoidal 2D pos embedding for an unpadded batch (adds a batch dim of 1)."""
  y = Tensor.arange(1, height + 1, dtype=dtypes.float32).reshape(1, height, 1).expand(1, height, width)
  x = Tensor.arange(1, width + 1, dtype=dtypes.float32).reshape(1, 1, width).expand(1, height, width)
  if normalize:
    eps = 1e-6
    y = y / (y[:, -1:, :] + eps) * scale
    x = x / (x[:, :, -1:] + eps) * scale
  dim_t = _sine_frequencies(num_pos_feats, temperature)
  pos_x = x[..., None] / dim_t
  pos_y = y[..., None] / dim_t
  pos_x = Tensor.stack(pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos(), dim=4).flatten(3)
  pos_y = Tensor.stack(pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos(), dim=4).flatten(3)
  return pos_y.cat(pos_x, dim=3).permute(0, 3, 1, 2)

def gen_sineembed_for_position(pos_tensor:Tensor, dim:int=128) -> Tensor:
  """Sine/cosine embedding of normalized boxes (cx, cy, w, h) -> (bs, nq, 4*dim) in y,x,w,h order."""
  scale = 2 * math.pi
  dim_t = _sine_frequencies(dim)
  def embed(coord:Tensor) -> Tensor:
    angle = (coord * scale)[..., None] / dim_t
    return Tensor.stack(angle[..., 0::2].sin(), angle[..., 1::2].cos(), dim=3).flatten(2)
  x_embed, y_embed = embed(pos_tensor[..., 0]), embed(pos_tensor[..., 1])
  w_embed, h_embed = embed(pos_tensor[..., 2]), embed(pos_tensor[..., 3])
  return y_embed.cat(x_embed, w_embed, h_embed, dim=2)

# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------
class MultiheadAttention:
  """Self-attention with PyTorch nn.MultiheadAttention parameter layout (in_proj_weight/bias)."""
  def __init__(self, embed_dim:int, num_heads:int):
    self.embed_dim, self.num_heads = embed_dim, num_heads
    self.in_proj_weight = Tensor.zeros(3 * embed_dim, embed_dim)
    self.in_proj_bias = Tensor.zeros(3 * embed_dim)
    self.out_proj = Linear(embed_dim, embed_dim, bias=True)

  def __call__(self, q:Tensor, k:Tensor, v:Tensor) -> Tensor:
    B, N, C = q.shape
    wq, wk, wv = self.in_proj_weight[:C], self.in_proj_weight[C:2 * C], self.in_proj_weight[2 * C:]
    bq, bk, bv = self.in_proj_bias[:C], self.in_proj_bias[C:2 * C], self.in_proj_bias[2 * C:]
    hd = C // self.num_heads
    def project(t:Tensor, w:Tensor, b:Tensor) -> Tensor:
      return t.linear(w.transpose(), b).reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
    qp, kp, vp = project(q, wq, bq), project(k, wk, bk), project(v, wv, bv)
    attn = (qp @ kp.transpose(-2, -1)) / math.sqrt(hd)
    out = attn.softmax(axis=-1) @ vp
    return self.out_proj(out.permute(0, 2, 1, 3).reshape(B, N, C))

class MSDeformAttn:
  def __init__(self, d_model:int=256, n_levels:int=1, n_heads:int=16, n_points:int=2):
    self.d_model, self.n_levels, self.n_heads, self.n_points = d_model, n_levels, n_heads, n_points
    self.sampling_offsets = Linear(d_model, n_heads * n_levels * n_points * 2)
    self.attention_weights = Linear(d_model, n_heads * n_levels * n_points)
    self.value_proj = Linear(d_model, d_model)
    self.output_proj = Linear(d_model, d_model)

  def __call__(self, query:Tensor, reference_points:Tensor, input_flatten:Tensor, spatial_shapes:list[tuple[int, int]]) -> Tensor:
    B, Lq, C = query.shape
    Lin = input_flatten.shape[1]
    assert sum(h * w for h, w in spatial_shapes) == Lin
    value = self.value_proj(input_flatten)                                         # B, Lin, C
    aw = self.attention_weights(query).reshape(B, Lq, self.n_heads, self.n_levels * self.n_points)
    offsets = self.sampling_offsets(query).reshape(B, Lq, self.n_heads, self.n_levels, self.n_points, 2)
    rp = reference_points[:, :, None, :, None, :]                                  # B, Lq, 1, Lref, 1, 4
    if reference_points.shape[-1] == 4:
      assert rp.shape[3] == self.n_levels or self.n_levels == 1
      sampling_locations = rp[..., :2] + offsets / self.n_points * rp[..., 2:] * 0.5
    elif reference_points.shape[-1] == 2:
      assert rp.shape[3] == self.n_levels
      normalizer = Tensor([[w, h] for h, w in spatial_shapes], dtype=dtypes.float32)  # (L,2) as (W,H)
      sampling_locations = rp[..., :2] + offsets / normalizer.reshape(1, 1, 1, self.n_levels, 1, 2)
    else:
      raise ValueError(f"reference_points last dim must be 2 or 4, got {reference_points.shape[-1]}")
    aw = aw.softmax(axis=-1)

    hd = C // self.n_heads
    value = value.reshape(B, Lin, self.n_heads, hd).permute(0, 2, 3, 1)            # B,H,hd,Lin
    sampling_grids = 2 * sampling_locations - 1                                     # [0,1] -> [-1,1]
    sampling_values = []
    start = 0
    for lvl, (h, w) in enumerate(spatial_shapes):
      v_l = value[:, :, :, start:start + h * w].reshape(B * self.n_heads, hd, h, w)
      grid_l = sampling_grids[:, :, :, lvl].permute(0, 2, 1, 3, 4).reshape(B * self.n_heads, Lq, self.n_points, 2)
      sampling_values.append(bilinear_grid_sample(v_l, grid_l, align_corners=False))
      start += h * w
    sv = sampling_values[0] if len(sampling_values) == 1 else Tensor.stack(*sampling_values, dim=-2).flatten(-2)
    aw2 = aw.permute(0, 2, 1, 3).reshape(B * self.n_heads, 1, Lq, self.n_levels * self.n_points)
    out = (sv * aw2).sum(-1).reshape(B, self.n_heads * hd, Lq).permute(0, 2, 1)
    return self.output_proj(out)

class TransformerDecoderLayer:
  def __init__(self, cfg:RFDETRConfig):
    d = cfg.hidden_dim
    self.self_attn = MultiheadAttention(d, cfg.sa_nheads)
    self.norm1 = LayerNorm(d)
    self.cross_attn = MSDeformAttn(d, n_levels=len(cfg.projector_scale), n_heads=cfg.ca_nheads, n_points=cfg.dec_n_points)
    self.linear1 = Linear(d, cfg.dim_feedforward)
    self.linear2 = Linear(cfg.dim_feedforward, d)
    self.norm2 = LayerNorm(d)
    self.norm3 = LayerNorm(d)

  def __call__(self, tgt:Tensor, memory:Tensor, query_pos:Tensor, reference_points:Tensor,
               spatial_shapes:list[tuple[int, int]]) -> Tensor:
    q = k = tgt + query_pos
    tgt = self.norm1(tgt + self.self_attn(q, k, tgt))
    tgt = self.norm2(tgt + self.cross_attn(tgt + query_pos, reference_points, memory, spatial_shapes))
    tgt = self.norm3(tgt + self.linear2(self.linear1(tgt).relu()))
    return tgt

class TransformerDecoder:
  def __init__(self, cfg:RFDETRConfig):
    self.layers = [TransformerDecoderLayer(cfg) for _ in range(cfg.dec_layers)]
    self.norm = LayerNorm(cfg.hidden_dim) if cfg.decoder_norm_type == "LN" else None
    self.ref_point_head = MLP(2 * cfg.hidden_dim, cfg.hidden_dim, cfg.hidden_dim, 2)
    self.cfg = cfg

  def __call__(self, tgt:Tensor, memory:Tensor, pos:Tensor, refpoints_unsigmoid:Tensor,
               spatial_shapes:list[tuple[int, int]], return_intermediates:bool=False) -> tuple[Tensor, Tensor]:
    cfg = self.cfg
    # lite_refpoint_refine: references computed once from the initial boxes
    obj_center = refpoints_unsigmoid
    refpoints_input = obj_center[:, :, None]                          # valid_ratios are 1 (no padding)
    query_sine_embed = gen_sineembed_for_position(obj_center, cfg.hidden_dim // 2)
    query_pos = self.ref_point_head(query_sine_embed)
    output = tgt
    if not return_intermediates:
      for layer in self.layers:
        output = layer(output, memory, query_pos, refpoints_input, spatial_shapes)
      if self.norm is not None: output = self.norm(output)
      return output, refpoints_unsigmoid.unsqueeze(0)
    intermediates = []
    for layer in self.layers:
      output = layer(output, memory, query_pos, refpoints_input, spatial_shapes)
      intermediates.append(self.norm(output) if self.norm is not None else output)
    return Tensor.stack(*intermediates, dim=0), refpoints_unsigmoid.unsqueeze(0)

class Transformer:
  def __init__(self, cfg:RFDETRConfig):
    self.cfg = cfg
    self.decoder = TransformerDecoder(cfg)
    g = cfg.group_detr
    self.enc_output = [Linear(cfg.hidden_dim, cfg.hidden_dim) for _ in range(g)]
    self.enc_output_norm = [LayerNorm(cfg.hidden_dim) for _ in range(g)]
    self.enc_out_class_embed = [Linear(cfg.hidden_dim, cfg.num_output_classes) for _ in range(g)]
    self.enc_out_bbox_embed = [MLP(cfg.hidden_dim, cfg.hidden_dim, 4, 3) for _ in range(g)]

  def __call__(self, srcs:list[Tensor], pos_embeds:list[Tensor], refpoint_embed:Tensor, query_feat:Tensor,
               class_embed:Linear, bbox_embed:MLP, return_intermediates:bool=False, return_hidden:bool=False):
    cfg = self.cfg
    assert len(srcs) == 1
    src = srcs[0]
    B, C, h, w = src.shape
    memory = src.flatten(2).transpose(1, 2)                            # B, h*w, C
    lvl_pos_embed = pos_embeds[0].flatten(2).transpose(1, 2)

    # gen_encoder_output_proposals (unpadded, unsigmoid=False)
    grid_y, grid_x = _meshgrid_ij(w, h)
    grid = grid_x.unsqueeze(-1).cat(grid_y.unsqueeze(-1), dim=-1)      # h, w, 2
    scale = Tensor([[w, h]], dtype=dtypes.float32).reshape(1, 1, 1, 2)
    proposal_grid = (grid.unsqueeze(0) + 0.5) / scale
    wh = Tensor.full((1, h, w, 2), 0.05)                               # level 0: 0.05 * 2**0
    proposals = proposal_grid.cat(wh, dim=-1).expand(B, h, w, 4).reshape(B, h * w, 4)
    valid = ((proposals > 0.01) & (proposals < 0.99)).all(axis=-1, keepdim=True)
    proposals = valid.where(proposals, 0.0)
    output_memory = valid.where(memory, 0.0)

    # two-stage query selection (group 0 only at inference)
    prenorm = self.enc_output[0](output_memory)
    enc_logits = self.enc_out_class_embed[0](self.enc_output_norm[0](prenorm))
    scores = enc_logits.max(axis=-1)                                   # B, h*w
    topk = min(cfg.num_queries, h * w)
    _, idx = scores.topk(topk, dim=1)
    idx3 = idx.reshape(B, topk, 1).expand(B, topk, C)
    prenorm_sel = prenorm.gather(1, idx3)
    proposals_sel = proposals.gather(1, idx.reshape(B, topk, 1).expand(B, topk, 4))
    memory_ts = self.enc_output_norm[0](prenorm_sel)
    delta = self.enc_out_bbox_embed[0](memory_ts)
    cxcy = delta[..., :2] * proposals_sel[..., 2:] + proposals_sel[..., :2]
    wh_box = delta[..., 2:].exp() * proposals_sel[..., 2:]
    refpoint_embed_ts = cxcy.cat(wh_box, dim=-1)

    tgt = query_feat[:topk].reshape(1, topk, C).expand(B, topk, C)
    ref_l = refpoint_embed[:topk].reshape(1, topk, 4).expand(B, topk, 4)
    if cfg.bbox_reparam:
      ref_cxcy = ref_l[..., :2] * refpoint_embed_ts[..., 2:] + refpoint_embed_ts[..., :2]
      ref_wh = ref_l[..., 2:].exp() * refpoint_embed_ts[..., 2:]
      refpoints_unsigmoid = ref_cxcy.cat(ref_wh, dim=-1)
    else:
      refpoints_unsigmoid = ref_l + refpoint_embed_ts

    hs, references = self.decoder(tgt, memory, lvl_pos_embed, refpoints_unsigmoid, [(h, w)],
                                  return_intermediates=return_intermediates)
    hs_final = hs[-1] if return_intermediates else hs
    # heads
    outputs_class = class_embed(hs)
    coord_delta = bbox_embed(hs)
    refs = references if return_intermediates else references[-1]
    if cfg.bbox_reparam:
      out_cxcy = coord_delta[..., :2] * refs[..., 2:] + refs[..., :2]
      out_wh = coord_delta[..., 2:].exp() * refs[..., 2:]
      outputs_coord = out_cxcy.cat(out_wh, dim=-1)
    else:
      outputs_coord = (coord_delta + refs).sigmoid()
    if not return_intermediates:
      out = {"pred_logits": outputs_class, "pred_boxes": outputs_coord}
    else:
      out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}
      out["aux_outputs"] = [{"pred_logits": outputs_class[i], "pred_boxes": outputs_coord[i]} for i in range(cfg.dec_layers - 1)]
      enc_cls = self.enc_out_class_embed[0](memory_ts)
      out["enc_outputs"] = {"pred_logits": enc_cls, "pred_boxes": refpoint_embed_ts}
    return (out, hs_final) if return_hidden else out

# ---------------------------------------------------------------------------
# Segmentation head (RF-DETR-Seg)
# ---------------------------------------------------------------------------
class DepthwiseConvBlock:
  """ConvNeXt block without MLP subnet from rfdetr.models.heads.segmentation."""
  def __init__(self, dim:int):
    self.dim = dim
    self.dwconv = Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
    self.norm = LayerNorm(dim, eps=1e-6)
    self.pwconv1 = Linear(dim, dim)

  def __call__(self, x:Tensor) -> Tensor:
    inp = x
    x = self.dwconv(x).permute(0, 2, 3, 1)
    x = self.pwconv1(self.norm(x)).gelu(approximate="none").permute(0, 3, 1, 2)
    return x + inp

class SegMLPBlock:
  """RF-DETR segmentation query MLP block with residual connection."""
  def __init__(self, dim:int):
    self.norm_in = LayerNorm(dim)
    # index 1 stays unused to match the reference ModuleList [Linear, GELU, Linear] state-dict keys
    self.layers = [Linear(dim, dim * 4), None, Linear(dim * 4, dim)]

  def __call__(self, x:Tensor) -> Tensor:
    inp = x
    x = self.layers[0](self.norm_in(x)).gelu(approximate="none")
    return self.layers[2](x) + inp

class SegmentationHead:
  def __init__(self, in_dim:int, num_blocks:int, bottleneck_ratio:int|None=1, downsample_ratio:int=4):
    self.downsample_ratio = downsample_ratio
    self.interaction_dim = in_dim // bottleneck_ratio if bottleneck_ratio is not None else in_dim
    self.blocks = [DepthwiseConvBlock(in_dim) for _ in range(num_blocks)]
    self.spatial_features_proj = Conv2d(in_dim, self.interaction_dim, kernel_size=1, bias=True) if bottleneck_ratio is not None else None
    self.query_features_block = SegMLPBlock(in_dim)
    self.query_features_proj = Linear(in_dim, self.interaction_dim) if bottleneck_ratio is not None else None
    self.bias = Tensor.zeros(1)

  def __call__(self, spatial_features:Tensor, query_features:Tensor|list[Tensor]|tuple[Tensor, ...], image_size:tuple[int, int]) -> Tensor:
    if isinstance(query_features, (list, tuple)): query_features = query_features[-1]
    th, tw = image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio
    x = spatial_features.interpolate(size=(th, tw), mode="linear", align_corners=False)
    for block in self.blocks: x = block(x)
    if self.spatial_features_proj is not None: x = self.spatial_features_proj(x)
    qf = self.query_features_block(query_features)
    if self.query_features_proj is not None: qf = self.query_features_proj(qf)
    B, N, C = qf.shape
    H, W = x.shape[2:]
    return qf.matmul(x.reshape(B, C, H * W)).reshape(B, N, H, W) + self.bias

# ---------------------------------------------------------------------------
# Top-level detector
# ---------------------------------------------------------------------------
class RFDETR:
  def __init__(self, cfg:RFDETRConfig = NANO_CONFIG):
    self.cfg = cfg
    self.backbone = [Backbone(cfg)]                   # + position embedding has no params (not registered)
    self.transformer = Transformer(cfg)
    self.class_embed = Linear(cfg.hidden_dim, cfg.num_output_classes)
    self.bbox_embed = MLP(cfg.hidden_dim, cfg.hidden_dim, 4, 3)
    self.refpoint_embed = Embedding(cfg.num_queries * cfg.group_detr, 4)
    self.query_feat = Embedding(cfg.num_queries * cfg.group_detr, cfg.hidden_dim)
    if cfg.segmentation_head:
      self.segmentation_head = SegmentationHead(cfg.hidden_dim, cfg.seg_blocks or cfg.dec_layers,
                                                downsample_ratio=cfg.mask_downsample_ratio)

  def __call__(self, pixel_values:Tensor, return_intermediates:bool=False):
    cfg = self.cfg
    raw_feats = self.backbone[0](pixel_values)
    B, _, h, w = raw_feats[0].shape
    pos = [position_embedding_sine(h, w, cfg.hidden_dim // 2, normalize=True).expand(B, -1, -1, -1)]
    if cfg.segmentation_head:
      out, hs_final = self.transformer(raw_feats, pos, self.refpoint_embed.weight, self.query_feat.weight,
                                       self.class_embed, self.bbox_embed, return_intermediates=return_intermediates,
                                       return_hidden=True)
      out["pred_masks"] = self.segmentation_head(raw_feats[0], hs_final, (cfg.resolution, cfg.resolution))
      return out
    return self.transformer(raw_feats, pos, self.refpoint_embed.weight, self.query_feat.weight,
                            self.class_embed, self.bbox_embed, return_intermediates=return_intermediates)

  @staticmethod
  def load_weights(model:"RFDETR", weights_path:str|None=None) -> list[Tensor]:
    if weights_path is None: weights_path = fetch(model.cfg.weight_url)
    return load_state_dict(model, safe_load(weights_path), strict=True, verbose=False)

def _upsample_masks_bilinear(masks:np.ndarray, out_h:int, out_w:int) -> np.ndarray:
  """(K,Hm,Wm) float32 mask logits -> (K,out_h,out_w) bool, matching torch F.interpolate(bilinear, align_corners=False) > 0."""
  K, H, W = masks.shape
  if K == 0: return np.zeros((0, out_h, out_w), dtype=bool)
  ys = np.maximum((np.arange(out_h, dtype=np.float32) + 0.5) * (H / out_h) - 0.5, 0.0)
  xs = np.maximum((np.arange(out_w, dtype=np.float32) + 0.5) * (W / out_w) - 0.5, 0.0)
  y0 = np.minimum(np.floor(ys).astype(np.int64), H - 1)
  x0 = np.minimum(np.floor(xs).astype(np.int64), W - 1)
  y1 = np.minimum(y0 + 1, H - 1)
  x1 = np.minimum(x0 + 1, W - 1)
  wy = (ys - y0).astype(np.float32)
  wx = (xs - x0).astype(np.float32)
  wy0, wy1 = (1.0 - wy)[None, :, None], wy[None, :, None]
  wx0, wx1 = (1.0 - wx)[None, None, :], wx[None, None, :]
  out = np.empty((K, out_h, out_w), dtype=bool)
  for k0 in range(0, K, 16):
    v = masks[k0:k0 + 16]
    vx = v[:, :, x0] * wx0 + v[:, :, x1] * wx1
    out[k0:k0 + 16] = (vx[:, y0, :] * wy0 + vx[:, y1, :] * wy1) > 0.0
  return out

def postprocess(outputs:dict[str, Tensor], image_size:tuple[int, int] = (384, 384), num_select:int = 300,
                threshold:float|None = None) -> dict[str, np.ndarray] | list[dict[str, np.ndarray]]:
  """Decode raw outputs into top-k detections in pixel xyxy boxes.

  Returns dict with scores, labels, boxes (N,4 xyxy), query_indices, sorted by score descending.
  For segmentation outputs (``pred_masks`` present) also returns ``masks``: (N,H,W) bool masks
  upsampled bilinearly to the model input resolution and thresholded at logit > 0.
  """
  H, W = image_size
  logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]
  B, Q, C = logits.shape
  prob = logits.sigmoid().reshape(B, Q * C)
  order = prob.argsort(dim=1, descending=True)
  if num_select is not None:
    order = order[:, :min(num_select, Q * C)]
  idx = order.reshape(B, -1)
  scores = prob.gather(1, idx)
  query_idx = idx // C
  labels = idx % C
  sel_boxes = boxes.gather(1, query_idx.reshape(B, -1, 1).expand(B, idx.shape[1], 4))
  masks_raw = outputs.get("pred_masks")
  masks_np = masks_raw.numpy() if masks_raw is not None else None
  res = []
  for b in range(B):
    s = scores[b].numpy()
    l = labels[b].numpy()
    qi = query_idx[b].numpy()
    bx = sel_boxes[b].numpy()
    cx, cy, bw, bh = bx[:, 0], bx[:, 1], bx[:, 2], bx[:, 3]
    xyxy = np.stack([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H], axis=-1)
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, W)
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, H)
    if threshold is not None:
      keep = s > threshold
      s, l, qi, xyxy = s[keep], l[keep], qi[keep], xyxy[keep]
    r = {"scores": s, "labels": l, "boxes": xyxy, "query_indices": qi}
    if masks_np is not None:
      r["masks"] = _upsample_masks_bilinear(masks_np[b][qi].astype(np.float32), H, W)
    res.append(r)
  return res[0] if B == 1 else res

__all__ = [
  "RFDETR", "RFDETRConfig", "NANO_CONFIG", "SMALL_CONFIG", "MEDIUM_CONFIG", "LARGE_CONFIG",
  "SEG_NANO_CONFIG", "SEG_SMALL_CONFIG", "SEG_MEDIUM_CONFIG", "SEG_LARGE_CONFIG", "SEG_XLARGE_CONFIG", "SEG_2XLARGE_CONFIG",
  "CONFIGS", "MODEL_URLS", "bilinear_grid_sample", "position_embedding_sine", "gen_sineembed_for_position", "postprocess",
]
