"""Native LibreYOLO26 detection models in tinygrad.

Architecture (inference, detection task):
  - HGNetv2 backbone (B0 / B2 / B4 / B5) with P2..P5 features
  - CSP-PAFPN neck with PyramidPool SPPF, DWConv downsample and PartialAttention on P5
  - Decoupled anchor-free head: dense box towers, depthwise-separable class towers,
    direct distance regression + sigmoid class scores, decoded to pixel xyxy boxes.

Weights are converted from the official Apache-2.0 LibreYOLO26 checkpoints
(HuggingFace ``LibreYOLO/LibreYOLO26{n,s,m,l,xl}``) with BatchNorm folded into the
preceding convolution.  The module tree mirrors the fused PyTorch state_dict names,
so loading is a 1:1 mapping.
"""
from __future__ import annotations

import math, os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes, nn
from tinygrad.nn.state import get_state_dict, load_state_dict
from extra.models import libreyolo26_kernels as _K


@dataclass(frozen=True)
class Scale:
  backbone: str
  neck: tuple[int, int, int]
  depth: int
  box: tuple[int, int, int]
  cls: tuple[int, int, int]
  fast_stem: bool = False
  p2: bool = False
  masks: int = 0
  proto: int = 0
  mask: int = 0


SCALES: dict[str, Scale] = {
  "n": Scale("B0", (64, 128, 192), 1, (48, 64, 64), (64, 96, 128), fast_stem=True, masks=32, proto=48, mask=48),
  "s": Scale("B2", (128, 192, 256), 1, (64, 64, 64), (128, 128, 128), masks=64, proto=96, mask=64),
  "m": Scale("B2", (192, 256, 320), 2, (64, 64, 64), (192, 192, 192), masks=64, proto=128, mask=96),
  "l": Scale("B4", (256, 384, 512), 3, (64, 96, 128), (256, 320, 384), p2=True, masks=64, proto=160, mask=112),
  "xl": Scale("B5", (304, 432, 544), 3, (96, 128, 160), (304, 368, 432), p2=True, masks=80, proto=192, mask=128),
}

# HGNetv2 configs: stage -> (in_ch, mid_ch, out_ch, blocks, downsample, light_block, kernel, layers)
HG_ARCHS: dict[str, dict] = {
  "B0": {
    "stem": [3, 16, 16],
    "stages": [[16, 16, 64, 1, False, False, 3, 3], [64, 32, 256, 1, True, False, 3, 3],
               [256, 64, 512, 2, True, True, 5, 3], [512, 128, 1024, 1, True, True, 5, 3]],
  },
  "B2": {
    "stem": [3, 24, 32],
    "stages": [[32, 32, 96, 1, False, False, 3, 4], [96, 64, 384, 1, True, False, 3, 4],
               [384, 128, 768, 3, True, True, 5, 4], [768, 256, 1536, 1, True, True, 5, 4]],
  },
  "B4": {
    "stem": [3, 32, 48],
    "stages": [[48, 48, 128, 1, False, False, 3, 6], [128, 96, 512, 1, True, False, 3, 6],
               [512, 192, 1024, 3, True, True, 5, 6], [1024, 384, 2048, 1, True, True, 5, 6]],
  },
  "B5": {
    "stem": [3, 32, 64],
    "stages": [[64, 64, 128, 1, False, False, 3, 6], [128, 128, 512, 2, True, False, 3, 6],
               [512, 256, 1024, 5, True, True, 5, 6], [1024, 512, 2048, 2, True, True, 5, 6]],
  },
}


class Conv2d(nn.Conv2d):
  """Conv2d with fp32 accumulation for fp16 inputs (matches PyTorch/Tensor Core semantics)."""
  def __call__(self, x:Tensor) -> Tensor:
    if x.dtype == dtypes.float16:
      y = x.conv2d(self.weight, self.bias, self.groups, self.stride, self.dilation, self.padding, dtype=dtypes.float32)
      return y.cast(dtypes.float16)
    return x.conv2d(self.weight, self.bias, self.groups, self.stride, self.dilation, self.padding)


class ConvBNAct:
  """Conv (bias folded from BN) + activation."""
  def __init__(self, in_ch:int, out_ch:int, kernel:int=3, stride:int=1, groups:int=1, act:Optional[str]="silu", padding:Optional[int]=None):
    if padding is None: padding = kernel // 2
    self.conv = Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, groups=groups, bias=True)
    self.act = act

  def __call__(self, x:Tensor) -> Tensor:
    y = self.conv(x)
    if self.act == "silu": return y.silu()
    if self.act == "relu": return y.relu()
    return y

  def forward_nhwc(self, x:Tensor, res:Optional[Tensor]=None, out_nchw_f32:bool=False) -> Tensor:
    c = self.conv
    k = c.weight.shape[2]
    if c.groups > 1:
      return _K.nhwc_dwconv(x, c.weight, c.bias, stride=c.stride, padding=c.padding, act=self.act, res=res)
    if k == 1:
      return _K.nhwc_conv1x1(x, c.weight, c.bias, act=self.act, res=res, out_nchw_f32=out_nchw_f32)
    return _K.nhwc_conv_kxk(x, c.weight, c.bias, stride=c.stride, padding=c.padding, act=self.act, res=res)


class DWConv:
  def __init__(self, in_ch:int, out_ch:int, stride:int=1):
    self.dw = ConvBNAct(in_ch, in_ch, 3, stride=stride, groups=in_ch)
    self.pw = ConvBNAct(in_ch, out_ch, 1)

  def __call__(self, x:Tensor) -> Tensor: return self.pw(self.dw(x))
  def forward_nhwc(self, x:Tensor, res:Optional[Tensor]=None) -> Tensor:
    return self.pw.forward_nhwc(self.dw.forward_nhwc(x), res=res)


class Bottleneck:
  def __init__(self, ch:int):
    self.cv1 = ConvBNAct(ch, ch, 3)
    self.cv2 = ConvBNAct(ch, ch, 3)

  def __call__(self, x:Tensor) -> Tensor: return self.cv2(self.cv1(x))
  def forward_nhwc(self, x:Tensor) -> Tensor: return self.cv2.forward_nhwc(self.cv1.forward_nhwc(x))


class CSPStage:
  def __init__(self, in_ch:int, out_ch:int, depth:int):
    hidden = out_ch // 2
    self.in_proj = ConvBNAct(in_ch, 2 * hidden, 1)
    self.blocks = [Bottleneck(hidden) for _ in range(depth)]
    self.out_proj = ConvBNAct((2 + depth) * hidden, out_ch, 1)

  def __call__(self, x:Tensor) -> Tensor:
    y = self.in_proj(x)
    steps = [y[:, :y.shape[1]//2], y[:, y.shape[1]//2:]]
    cur = steps[-1]
    for block in self.blocks:
      cur = block(cur)
      steps.append(cur)
    return self.out_proj(Tensor.cat(*steps, dim=1))

  def forward_nhwc(self, x:Tensor) -> Tensor:
    y = self.in_proj.forward_nhwc(x)
    s0, s1 = _K.nhwc_split2(y)
    steps = [s0, s1]
    cur = s1
    for block in self.blocks:
      cur = block.forward_nhwc(cur)
      steps.append(cur)
    return self.out_proj.forward_nhwc(_K.nhwc_cat(steps))


class PyramidPool:
  def __init__(self, ch:int):
    self.cv1 = ConvBNAct(ch, ch // 2, 1)
    self.cv2 = ConvBNAct(ch // 2 * 4, ch, 1)

  def __call__(self, x:Tensor) -> Tensor:
    p = self.cv1(x)
    scales = [p]
    for _ in range(3):
      p = p.max_pool2d(kernel_size=(5, 5), stride=(1, 1), padding=2)
      scales.append(p)
    return x + self.cv2(Tensor.cat(*scales, dim=1))

  def forward_nhwc(self, x:Tensor) -> Tensor:
    p = self.cv1.forward_nhwc(x)
    scales = [p]
    for _ in range(3):
      p = _K.nhwc_maxpool(p, 5, 1, 2, 2, 2, 2)
      scales.append(p)
    return self.cv2.forward_nhwc(_K.nhwc_cat(scales), res=x)


class PartialAttention:
  HEADS = 4
  def __init__(self, ch:int):
    half = ch // 2
    value = half // self.HEADS
    key = max(16, 16 * math.ceil(value // 2 / 16))
    self.halves = [half, half]
    self.head_sizes = [key, key, value]
    self.scale = key ** -0.5
    self.in_proj = ConvBNAct(ch, ch, 1)
    self.pos_embed = ConvBNAct(half, half, 3, groups=half, act=None)
    self.qkv_proj = ConvBNAct(half, self.HEADS * sum(self.head_sizes), 1, act=None)
    self.attn_proj = ConvBNAct(half, half, 1, act=None)
    self.mlp = [ConvBNAct(half, 2 * half, 1), ConvBNAct(2 * half, half, 1, act=None)]
    self.out_proj = ConvBNAct(ch, ch, 1)

  def attend(self, x:Tensor) -> Tensor:
    b, _, h, w = x.shape
    per_head = self.qkv_proj(x).reshape(b, self.HEADS, -1, h * w)
    k = self.head_sizes[0]; v = self.head_sizes[2]
    q = per_head[:, :, :k, :]
    ks = per_head[:, :, k:2*k, :]
    vs = per_head[:, :, 2*k:2*k+v, :]
    weights = ((q.transpose(2, 3) @ ks) * self.scale).softmax(axis=-1)
    gathered = vs @ weights.transpose(2, 3)
    return self.attn_proj(gathered.reshape(b, -1, h, w))

  def __call__(self, x:Tensor) -> Tensor:
    y = self.in_proj(x)
    half = y.shape[1] // 2
    waiting, active = y[:, :half], y[:, half:]
    active = active + self.pos_embed(active)
    active = active + self.attend(active)
    active = active + self.mlp[1](self.mlp[0](active))
    return self.out_proj(Tensor.cat(waiting, active, dim=1))

  def forward_nhwc(self, x:Tensor) -> Tensor:
    y = self.in_proj.forward_nhwc(x)
    waiting, active = _K.nhwc_split2(y)
    active = self.pos_embed.forward_nhwc(active, res=active)
    _, h, w, _ = active.shape
    k, _, v = self.head_sizes
    per_head = self.qkv_proj.forward_nhwc(active).reshape(1, h * w, self.HEADS, 2 * k + v).transpose(1, 2)
    q = per_head[:, :, :, :k].contiguous()
    ks = per_head[:, :, :, k:2*k].transpose(2, 3).contiguous()
    vs = per_head[:, :, :, 2*k:2*k+v].contiguous()
    weights = ((q @ ks) * self.scale).softmax(axis=-1)
    gathered = (weights @ vs).transpose(1, 2).reshape(1, h, w, self.HEADS * v).contiguous()
    active = self.attn_proj.forward_nhwc(gathered, res=active)
    active = self.mlp[1].forward_nhwc(self.mlp[0].forward_nhwc(active), res=active)
    return self.out_proj.forward_nhwc(_K.nhwc_cat([waiting, active]))


class Identity:
  def __call__(self, x:Tensor) -> Tensor: return x


class FastStem:
  def __init__(self, mid_ch:int, out_ch:int):
    self.c1 = ConvBNAct(3, mid_ch, 3, stride=2, act="relu")
    self.c2 = ConvBNAct(mid_ch, out_ch, 3, stride=2, act="relu")

  def __call__(self, x:Tensor) -> Tensor: return self.c2(self.c1(x))
  def forward_nhwc(self, x_nchw:Tensor) -> Tensor:
    x = _K.nhwc_stem1(x_nchw, self.c1.conv.weight, self.c1.conv.bias, self.c1.act)
    return self.c2.forward_nhwc(x)


class StemBlock:
  def __init__(self, in_ch:int, mid_ch:int, out_ch:int):
    self.stem1 = ConvBNAct(in_ch, mid_ch, 3, stride=2, act="relu")
    self.stem2a = ConvBNAct(mid_ch, mid_ch // 2, 2, stride=1, act="relu", padding=0)
    self.stem2b = ConvBNAct(mid_ch // 2, mid_ch, 2, stride=1, act="relu", padding=0)
    self.stem3 = ConvBNAct(mid_ch * 2, mid_ch, 3, stride=2, act="relu")
    self.stem4 = ConvBNAct(mid_ch, out_ch, 1, stride=1, act="relu")

  def __call__(self, x:Tensor) -> Tensor:
    x = self.stem1(x)
    x = x.pad(((0, 0), (0, 0), (0, 1), (0, 1)))
    x2 = self.stem2a(x)
    x2 = x2.pad(((0, 0), (0, 0), (0, 1), (0, 1)))
    x2 = self.stem2b(x2)
    x1 = x.max_pool2d(kernel_size=(2, 2), stride=(1, 1), ceil_mode=True)
    # Fuse the channel concat into stem3: conv(cat(x1, x2), W) = conv(x1, W[:, :C]) + conv(x2, W[:, C:]).
    # This avoids materializing a 48-channel 320x320 concat buffer through a slow layout-copy kernel.
    conv = self.stem3.conv
    c = x1.shape[1]
    w, b = conv.weight, conv.bias
    def half_conv(inp:Tensor, wp:Tensor) -> Tensor:
      if inp.dtype == dtypes.float16:
        return inp.conv2d(wp, None, 1, (2, 2), (1, 1), 1, dtype=dtypes.float32).cast(dtypes.float16)
      return inp.conv2d(wp, None, 1, (2, 2), (1, 1), 1)
    y = half_conv(x1, w[:, :c]) + half_conv(x2, w[:, c:]) + b.reshape(1, -1, 1, 1)
    y = y.relu() if self.stem3.act == "relu" else (y.silu() if self.stem3.act == "silu" else y)
    return self.stem4(y)

  def forward_nhwc(self, x_nchw:Tensor) -> Tensor:
    x = _K.nhwc_stem1(x_nchw, self.stem1.conv.weight, self.stem1.conv.bias, self.stem1.act)
    x2 = _K.nhwc_conv_kxk(x, self.stem2a.conv.weight, self.stem2a.conv.bias, stride=1, padding=(0, 0, 1, 1), act=self.stem2a.act)
    x2 = _K.nhwc_conv_kxk(x2, self.stem2b.conv.weight, self.stem2b.conv.bias, stride=1, padding=(0, 0, 1, 1), act=self.stem2b.act)
    x1 = _K.nhwc_maxpool(x, 2, 1, 0, 0, 1, 1, pad_val=0.0)
    y = _K.nhwc_conv_kxk(_K.nhwc_cat([x1, x2]), self.stem3.conv.weight, self.stem3.conv.bias, stride=2, padding=1, act=self.stem3.act)
    return self.stem4.forward_nhwc(y)


class LightConvBNAct:
  def __init__(self, in_ch:int, out_ch:int, kernel:int):
    self.conv1 = ConvBNAct(in_ch, out_ch, 1, act=None)
    self.conv2 = ConvBNAct(out_ch, out_ch, kernel, groups=out_ch, act="relu")

  def __call__(self, x:Tensor) -> Tensor: return self.conv2(self.conv1(x))
  def forward_nhwc(self, x:Tensor) -> Tensor: return self.conv2.forward_nhwc(self.conv1.forward_nhwc(x))


class HG_Block:
  def __init__(self, in_ch:int, mid_ch:int, out_ch:int, layers:int, kernel:int, residual:bool, light:bool):
    self.residual = residual
    self.layers = []
    for i in range(layers):
      ic = in_ch if i == 0 else mid_ch
      self.layers.append(LightConvBNAct(ic, mid_ch, kernel) if light else ConvBNAct(ic, mid_ch, kernel, act="relu"))
    total = in_ch + layers * mid_ch
    self.aggregation = [ConvBNAct(total, out_ch // 2, 1, act="relu"), ConvBNAct(out_ch // 2, out_ch, 1, act="relu")]

  def __call__(self, x:Tensor) -> Tensor:
    out = [x]
    y = x
    for layer in self.layers:
      y = layer(y)
      out.append(y)
    y = self.aggregation[1](self.aggregation[0](Tensor.cat(*out, dim=1)))
    return y + x if self.residual else y

  def forward_nhwc(self, x:Tensor) -> Tensor:
    out = [x]
    y = x
    for layer in self.layers:
      y = layer.forward_nhwc(y)
      out.append(y)
    return self.aggregation[1].forward_nhwc(self.aggregation[0].forward_nhwc(_K.nhwc_cat(out)), res=x if self.residual else None)


class HG_Stage:
  def __init__(self, in_ch:int, mid_ch:int, out_ch:int, blocks:int, downsample:bool, light:bool, kernel:int, layers:int):
    self.downsample = ConvBNAct(in_ch, in_ch, 3, stride=2, groups=in_ch, act=None) if downsample else None
    self.blocks = [HG_Block(in_ch if i == 0 else out_ch, mid_ch, out_ch, layers, kernel, i != 0, light) for i in range(blocks)]

  def __call__(self, x:Tensor) -> Tensor:
    if self.downsample is not None: x = self.downsample(x)
    for block in self.blocks: x = block(x)
    return x

  def forward_nhwc(self, x:Tensor) -> Tensor:
    if self.downsample is not None: x = self.downsample.forward_nhwc(x)
    for block in self.blocks: x = block.forward_nhwc(x)
    return x


class Backbone:
  def __init__(self, name:str, fast_stem:bool=False):
    arch = HG_ARCHS[name]
    stem = arch["stem"]
    self.stem = FastStem(24, stem[2]) if fast_stem else StemBlock(*stem)
    self.channels = []
    for i, (in_ch, mid_ch, out_ch, blocks, down, light, kernel, layers) in enumerate(arch["stages"]):
      setattr(self, f"stages_{i}", HG_Stage(in_ch, mid_ch, out_ch, blocks, down, light, kernel, layers))
      self.channels.append(out_ch)

  def __call__(self, x:Tensor) -> list[Tensor]:
    x = self.stem(x)
    feats = []
    for i in range(4):
      x = getattr(self, f"stages_{i}")(x)
      feats.append(x)
    return feats

  def forward_nhwc(self, x_nchw:Tensor) -> list[Tensor]:
    x = self.stem.forward_nhwc(x_nchw)
    feats = []
    for i in range(4):
      x = getattr(self, f"stages_{i}").forward_nhwc(x)
      feats.append(x)
    return feats


def _resize_like(x:Tensor, ref:Tensor, mode:str="nearest") -> Tensor:
  return x.interpolate(size=ref.shape[-2:], mode=mode, align_corners=False)


class Neck:
  def __init__(self, in_ch:tuple[int, int, int], out_ch:tuple[int, int, int], depth:int, attention_out:bool=True):
    c3, c4, c5 = out_ch
    self.lat3 = ConvBNAct(in_ch[0], c3, 1)
    self.lat4 = ConvBNAct(in_ch[1], c4, 1)
    self.lat5 = ConvBNAct(in_ch[2], c5, 1)
    self.sppf = PyramidPool(c5)
    self.p5_ctx = PartialAttention(c5)
    self.fpn_p4 = CSPStage(c5 + c4, c4, depth)
    self.fpn_p3 = CSPStage(c4 + c3, c3, depth)
    self.down_p3 = DWConv(c3, c3, stride=2)
    self.pan_p4 = CSPStage(c3 + c4, c4, depth)
    self.down_p4 = DWConv(c4, c4, stride=2)
    self.pan_p5 = CSPStage(c4 + c5, c5, depth)
    self.pan_p5_ctx = PartialAttention(c5) if attention_out else None

  def __call__(self, p3:Tensor, p4:Tensor, p5:Tensor) -> list[Tensor]:
    p3, p4 = self.lat3(p3), self.lat4(p4)
    p5 = self.p5_ctx(self.sppf(self.lat5(p5)))
    n4 = self.fpn_p4(Tensor.cat(_resize_like(p5, p4), p4, dim=1))
    n3 = self.fpn_p3(Tensor.cat(_resize_like(n4, p3), p3, dim=1))
    o4 = self.pan_p4(Tensor.cat(self.down_p3(n3), n4, dim=1))
    o5 = self.pan_p5(Tensor.cat(self.down_p4(o4), p5, dim=1))
    return [n3, o4, self.pan_p5_ctx(o5) if self.pan_p5_ctx is not None else o5]

  def forward_nhwc(self, p3:Tensor, p4:Tensor, p5:Tensor) -> list[Tensor]:
    p3, p4 = self.lat3.forward_nhwc(p3), self.lat4.forward_nhwc(p4)
    p5 = self.p5_ctx.forward_nhwc(self.sppf.forward_nhwc(self.lat5.forward_nhwc(p5)))
    n4 = self.fpn_p4.forward_nhwc(_K.nhwc_cat([_K.nhwc_resize(p5, p4.shape[1], p4.shape[2], "nearest"), p4]))
    n3 = self.fpn_p3.forward_nhwc(_K.nhwc_cat([_K.nhwc_resize(n4, p3.shape[1], p3.shape[2], "nearest"), p3]))
    o4 = self.pan_p4.forward_nhwc(_K.nhwc_cat([self.down_p3.forward_nhwc(n3), n4]))
    o5 = self.pan_p5.forward_nhwc(_K.nhwc_cat([self.down_p4.forward_nhwc(o4), p5]))
    return [n3, o4, self.pan_p5_ctx.forward_nhwc(o5) if self.pan_p5_ctx is not None else o5]


def _flat(outputs:list[Tensor]) -> Tensor:
  return Tensor.cat(*[x.reshape(x.shape[0], x.shape[1], -1) for x in outputs], dim=2).transpose(1, 2)


class DetectHead:
  strides = (8, 16, 32)
  def __init__(self, scale:Scale, num_classes:int=80, p2_ch:int=0):
    self.num_classes = num_classes
    self.in_ch, self.box_ch = scale.neck, scale.box
    self.cls_ch = scale.cls
    self.box_towers = [[ConvBNAct(c, w, 3), ConvBNAct(w, w, 3), Conv2d(w, 4, 1, bias=True)] for c, w in zip(self.in_ch, self.box_ch)]
    self.p2_to_box = Conv2d(p2_ch, self.box_ch[0], 2, stride=2, padding=0, bias=True) if p2_ch else None
    self.cls_stems = [[DWConv(c, w), DWConv(w, w)] for c, w in zip(self.in_ch, self.cls_ch)]
    self.cls_preds = [Conv2d(w, num_classes, 1, bias=True) for w in self.cls_ch]
    self.ctx_s16_to_s8 = Conv2d(self.cls_ch[1], self.cls_ch[0], 1, bias=True)

  def raw(self, feats:list[Tensor], p2:Optional[Tensor], return_box_feats:bool=False):
    box_feats = []
    for i, (tower, feat) in enumerate(zip(self.box_towers, feats)):
      x = tower[0](feat)
      if i == 0 and self.p2_to_box is not None: x = x + self.p2_to_box(p2)
      box_feats.append(tower[1](x))
    cls_feats = [stem[1](stem[0](f)) for stem, f in zip(self.cls_stems, feats)]
    cls_feats[0] = cls_feats[0] + _resize_like(self.ctx_s16_to_s8(cls_feats[1]), cls_feats[0])
    boxes = [tower[2](x) for tower, x in zip(self.box_towers, box_feats)]
    scores = [pred(x) for pred, x in zip(self.cls_preds, cls_feats)]
    return (boxes, scores, box_feats) if return_box_feats else (boxes, scores)

  def raw_nhwc(self, feats:list[Tensor], p2:Optional[Tensor], return_box_feats:bool=False):
    box_feats = []
    for i, (tower, feat) in enumerate(zip(self.box_towers, feats)):
      x = tower[0].forward_nhwc(feat)
      if i == 0 and self.p2_to_box is not None:
        x = _K.nhwc_conv_kxk(p2, self.p2_to_box.weight, self.p2_to_box.bias, stride=2, padding=0, res=x)
      box_feats.append(tower[1].forward_nhwc(x))
    cls_feats = [stem[1].forward_nhwc(stem[0].forward_nhwc(f)) for stem, f in zip(self.cls_stems, feats)]
    ctx = _K.nhwc_conv1x1(cls_feats[1], self.ctx_s16_to_s8.weight, self.ctx_s16_to_s8.bias)
    cls_feats[0] = _K.nhwc_resize(ctx, cls_feats[0].shape[1], cls_feats[0].shape[2], "nearest", add=cls_feats[0])
    boxes = [_K.nhwc_conv1x1(x, tower[2].weight, tower[2].bias) for tower, x in zip(self.box_towers, box_feats)]
    scores = [_K.nhwc_conv1x1(x, pred.weight, pred.bias) for pred, x in zip(self.cls_preds, cls_feats)]
    return (boxes, scores, box_feats) if return_box_feats else (boxes, scores)

  def __call__(self, feats:list[Tensor], p2:Optional[Tensor]=None):
    boxes, scores = self.raw(feats, p2)
    return decode(boxes, scores, self.strides)

  def forward_nhwc(self, feats:list[Tensor], p2:Optional[Tensor]=None):
    boxes, scores = self.raw_nhwc(feats, p2)
    return decode_nhwc(boxes, scores, self.strides)


class Prototypes:
  """Mask prototypes at stride 4 from P3/P4/P5 and the P2 edge branch."""
  def __init__(self, in_ch:tuple[int, int, int], p2_ch:int, ch:int, num_masks:int, light:bool=False):
    self.p3_lat = ConvBNAct(in_ch[0], ch, 1)
    self.p4_lat = ConvBNAct(in_ch[1], ch, 1)
    self.p5_lat = ConvBNAct(in_ch[2], ch, 1)
    self.s8_refine = DWConv(ch, ch) if light else ConvBNAct(ch, ch, 3)
    self.p2_lat = ConvBNAct(p2_ch, ch, 1)
    self.s4_refine1 = DWConv(ch, ch)
    self.s4_refine2 = DWConv(ch, ch)
    self.out_proj = ConvBNAct(ch, num_masks, 1, act=None)

  def __call__(self, feats:list[Tensor], p2:Tensor) -> Tensor:
    p3, p4, p5 = feats
    x = self.p3_lat(p3) + _resize_like(self.p4_lat(p4), p3, "linear") + _resize_like(self.p5_lat(p5), p3, "linear")
    x = x + self.s8_refine(x)
    x = _resize_like(x, p2, "linear") + self.p2_lat(p2)
    x = x + self.s4_refine1(x)
    x = x + self.s4_refine2(x)
    return self.out_proj(x)

  def forward_nhwc(self, feats:list[Tensor], p2:Tensor) -> Tensor:
    p3, p4, p5 = feats
    x = self.p3_lat.forward_nhwc(p3)
    x = _K.nhwc_resize(self.p4_lat.forward_nhwc(p4), p3.shape[1], p3.shape[2], "linear", add=x)
    x = _K.nhwc_resize(self.p5_lat.forward_nhwc(p5), p3.shape[1], p3.shape[2], "linear", add=x)
    x = self.s8_refine.forward_nhwc(x, res=x)
    x = _K.nhwc_resize(x, p2.shape[1], p2.shape[2], "linear", add=self.p2_lat.forward_nhwc(p2))
    x = self.s4_refine1.forward_nhwc(x, res=x)
    x = self.s4_refine2.forward_nhwc(x, res=x)
    return self.out_proj.forward_nhwc(x, out_nchw_f32=True)


class SegmentHead(DetectHead):
  """Detection head plus mask coefficients, prototypes and mask-IoU quality."""
  def __init__(self, scale:Scale, num_classes:int=80, p2_ch:int=0):
    super().__init__(scale, num_classes, p2_ch if scale.p2 else 0)
    self.num_masks = scale.masks
    self.proto = Prototypes(self.in_ch, p2_ch, scale.proto, scale.masks, light=scale.fast_stem)
    ch = scale.mask
    self.mask_stems = [[DWConv(c, ch), DWConv(ch, ch)] if i == 0 else [ConvBNAct(c, ch, 3), ConvBNAct(ch, ch, 3)]
                       for i, c in enumerate(self.in_ch)]
    self.mask_preds = [Conv2d(ch, scale.masks, 1, bias=True) for _ in self.in_ch]
    self.mask_ctx_s16_to_s8 = Conv2d(ch, ch, 1, bias=True)
    self.box_to_mask = [Conv2d(c, ch, 1, bias=True) for c in self.box_ch]
    self.mask_iou_preds = [Conv2d(ch, 1, 1, bias=True) for _ in self.in_ch]

  def raw(self, feats:list[Tensor], p2:Optional[Tensor]):
    boxes, scores, box_feats = super().raw(feats, p2, return_box_feats=True)
    x = [stem[1](stem[0](f)) for stem, f in zip(self.mask_stems, feats)]
    x = [xi + b2m(bf) for xi, b2m, bf in zip(x, self.box_to_mask, box_feats)]
    x[0] = x[0] + _resize_like(self.mask_ctx_s16_to_s8(x[1]), x[0])
    masks = [pred(xi) for pred, xi in zip(self.mask_preds, x)]
    quality = [pred(xi) for pred, xi in zip(self.mask_iou_preds, x)]
    protos = self.proto(feats, p2)
    return boxes, scores, masks, quality, protos

  def __call__(self, feats:list[Tensor], p2:Optional[Tensor]):
    boxes, scores, masks, quality, protos = self.raw(feats, p2)
    out_boxes, out_scores = decode(boxes, scores, self.strides)
    return (out_boxes, out_scores, _flat(masks), protos.cast(dtypes.float32), _flat(quality).sigmoid())

  def forward_nhwc(self, feats:list[Tensor], p2:Optional[Tensor]):
    boxes, scores, box_feats = super().raw_nhwc(feats, p2, return_box_feats=True)
    x = [stem[1].forward_nhwc(stem[0].forward_nhwc(f)) for stem, f in zip(self.mask_stems, feats)]
    x = [_K.nhwc_conv1x1(bf, b2m.weight, b2m.bias, res=xi) for xi, b2m, bf in zip(x, self.box_to_mask, box_feats)]
    mctx = _K.nhwc_conv1x1(x[1], self.mask_ctx_s16_to_s8.weight, self.mask_ctx_s16_to_s8.bias)
    x[0] = _K.nhwc_resize(mctx, x[0].shape[1], x[0].shape[2], "nearest", add=x[0])
    masks = [_K.nhwc_conv1x1(xi, pred.weight, pred.bias) for pred, xi in zip(self.mask_preds, x)]
    quality = [_K.nhwc_conv1x1(xi, pred.weight, pred.bias) for pred, xi in zip(self.mask_iou_preds, x)]
    protos = self.proto.forward_nhwc(feats, p2)
    out_boxes, out_scores = decode_nhwc(boxes, scores, self.strides)
    return (out_boxes, out_scores, _K.nhwc_flat_cat3(masks, do_sigmoid=False), protos, _K.nhwc_flat_cat3(quality, do_sigmoid=True))


_CENTER_CACHE: dict[tuple, tuple[Tensor, Tensor]] = {}
def _centers_strides(sizes:tuple[tuple[int,int], ...], strides:tuple[int, ...], device):
  key = (sizes, strides, device)
  if key not in _CENTER_CACHE:
    cs, ss = [], []
    for (h, w), st in zip(sizes, strides):
      cols = np.arange(w, dtype=np.float32) + 0.5
      rows = np.arange(h, dtype=np.float32) + 0.5
      x = np.tile(cols, h)
      y = np.repeat(rows, w)
      cs.append(np.stack([x, y], axis=1))
      ss.append(np.full((h * w, 1), st, dtype=np.float32))
    _CENTER_CACHE[key] = (Tensor(np.concatenate(cs, axis=0), dtype=dtypes.float32, device=device).realize(),
                          Tensor(np.concatenate(ss, axis=0), dtype=dtypes.float32, device=device).realize())
  return _CENTER_CACHE[key]


def decode(boxes:list[Tensor], scores:list[Tensor], strides:tuple[int, ...]):
  centers, stride = _centers_strides(tuple((b.shape[-2], b.shape[-1]) for b in boxes), strides, boxes[0].device)
  d = _flat(boxes)
  top_left = (centers - d[..., :2]) * stride
  bottom_right = (centers + d[..., 2:]) * stride
  out_boxes = Tensor.cat(top_left, bottom_right, dim=-1)
  out_scores = _flat(scores).sigmoid()
  return out_boxes, out_scores


def decode_nhwc(boxes:list[Tensor], scores:list[Tensor], strides:tuple[int, ...]):
  centers, stride = _centers_strides(tuple((b.shape[1], b.shape[2]) for b in boxes), strides, boxes[0].device)
  d = _K.nhwc_flat_cat3(boxes, do_sigmoid=False)
  top_left = (centers - d[..., :2]) * stride
  bottom_right = (centers + d[..., 2:]) * stride
  out_boxes = Tensor.cat(top_left, bottom_right, dim=-1)
  out_scores = _K.nhwc_flat_cat3(scores, do_sigmoid=True)
  return out_boxes, out_scores


class BackboneWrapper:
  def __init__(self, name:str, fast_stem:bool):
    self.net = Backbone(name, fast_stem)


class LibreYOLO26:
  def __init__(self, size:str="n", num_classes:int=80, task:str="detect"):
    scale = SCALES[size]
    self.size, self.scale, self.num_classes, self.task = size, scale, num_classes, task
    self.backbone = BackboneWrapper(scale.backbone, scale.fast_stem)
    p2_ch, *in_ch = self.backbone.net.channels
    self.neck = Neck(in_ch, scale.neck, scale.depth, attention_out=size != "n")
    self.head = SegmentHead(scale, num_classes, p2_ch) if task == "segment" else DetectHead(scale, num_classes, p2_ch if scale.p2 else 0)

  def __call__(self, x:Tensor):
    if x.shape[0] == 1 and os.environ.get("LIBREYOLO_NHWC", "1") != "0" and _K.nhwc_fp16_supported(x):
      p2, *feats = self.backbone.net.forward_nhwc(x)
      return self.head.forward_nhwc(self.neck.forward_nhwc(*feats), p2 if (self.scale.p2 or self.task == "segment") else None)
    p2, *feats = self.backbone.net(x)
    return self.head(self.neck(*feats), p2 if (self.scale.p2 or self.task == "segment") else None)


def _conv_bn_fuse(w:np.ndarray, gamma:np.ndarray, beta:np.ndarray, mean:np.ndarray, var:np.ndarray, eps:float) -> tuple[np.ndarray, np.ndarray]:
  inv = (gamma / np.sqrt(var + eps)).astype(np.float64)
  return (w.astype(np.float64) * inv[:, None, None, None]).astype(np.float32), (beta - mean * inv).astype(np.float32)


def load_torch_checkpoint(path:str|Path, size:str|None=None) -> dict[str, np.ndarray]:
  """Load a LibreYOLO26 .pt checkpoint and fold every BatchNorm into its convolution."""
  import torch
  ck = torch.load(str(path), map_location="cpu", weights_only=False)
  sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
  if size is None and isinstance(ck, dict): size = ck.get("size")
  eps_bb: dict[str, float] = {}
  out: dict[str, np.ndarray] = {}
  keys = set(sd)
  for k, v in sd.items():
    if k.endswith(".bn.num_batches_tracked") or ".bn." in k and not (k.endswith(".bn.weight")): pass
  for k, v in sd.items():
    if ".sem_aux." in k: continue
    if k.endswith(".conv.weight") and k.replace(".conv.weight", ".bn.weight") in keys:
      pref = k[:-len("conv.weight")]
      # dfine backbone ConvBNAct uses default BatchNorm eps=1e-5; FastStem and neck/head ConvBNAct use 1e-3
      fast_stem = pref.startswith("backbone.net.stem.c")
      eps = 1e-5 if (pref.startswith("backbone.net.") and not fast_stem) else 1e-3
      w, b = _conv_bn_fuse(v.numpy(), sd[pref+"bn.weight"].numpy(), sd[pref+"bn.bias"].numpy(),
                           sd[pref+"bn.running_mean"].numpy(), sd[pref+"bn.running_var"].numpy(), eps)
      out[pref+"conv.weight"] = w
      out[pref+"conv.bias"] = b
    elif ".bn." in k:
      continue
    elif ".lab." in k or ".sem_aux." in k:
      continue
    else:
      out[k] = v.numpy()
  return out


def load_weights(model:LibreYOLO26, path:str|Path, fp16:bool=False, device:str|None=None) -> list[Tensor]:
  sd_np = load_torch_checkpoint(path, model.size)
  expected = get_state_dict(model)
  missing = sorted(set(expected) - set(sd_np))
  unexpected = sorted(set(sd_np) - set(expected))
  if missing or unexpected:
    raise RuntimeError(f"state_dict mismatch: missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})")
  bad = [(k, sd_np[k].shape, tuple(expected[k].shape)) for k in expected if tuple(sd_np[k].shape) != tuple(expected[k].shape)]
  if bad: raise RuntimeError(f"shape mismatch: {bad[:3]}")
  dev = device or expected[next(iter(expected))].device
  dt = dtypes.float16 if fp16 else dtypes.float32
  sd = {k: Tensor(v, device=dev, dtype=dt) for k, v in sd_np.items()}
  return load_state_dict(model, sd, strict=True, verbose=False)


class LibreYOLO26Graph:
  """CUDA-graph captured LibreYOLO26 inference helper (CUDA + fp16 path).

  Captures the full forward once and replays it with one cuGraphLaunch, removing host launch gaps.
  The input buffer is fixed (float32 NCHW, cast to fp16 inside the graph); new images are uploaded
  with cuMemcpyHtoDAsync. Returns a tuple of numpy arrays matching the model outputs (2 for detect,
  5 for segment). Set copy_outs=False to skip D2H copies (pure device timing).
  """
  def __init__(self, model:LibreYOLO26, input_shape:tuple[int, ...]=(1, 3, 640, 640), warmup:int=20):
    import ctypes
    from tinygrad import Device
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    if Device.DEFAULT.split(":")[0] != "CUDA": raise RuntimeError("LibreYOLO26Graph requires the CUDA device")
    self._cuda, self._check, self._ctypes = cuda, check, ctypes
    self._input_shape = tuple(input_shape)
    self._input = Tensor.zeros(*self._input_shape, dtype=dtypes.float32, device="CUDA").realize()

    @TinyJit
    def run(inp:Tensor):
      out = model(inp.cast(dtypes.float16))
      outs = tuple(t.contiguous() for t in out) if isinstance(out, tuple) else (out.contiguous(),)
      Tensor.realize(*outs)
      return outs
    self._jit = run
    for _ in range(warmup):
      res = run(self._input)
      res[0].numpy()

    dev = Device["CUDA"]
    self._stream = dev.streams[0]
    check(cuda.cuCtxSetCurrent(dev.context))
    check(cuda.cuStreamSynchronize(self._stream))
    graph, graph_exec = cuda.CUgraph(), cuda.CUgraphExec()
    check(cuda.cuStreamBeginCapture(self._stream))
    captured = run(self._input)
    check(cuda.cuStreamEndCapture(self._stream, ctypes.byref(graph)))
    check(cuda.cuGraphInstantiateWithFlags(ctypes.byref(graph_exec), graph, 0))
    self._graph, self._graph_exec = graph, graph_exec
    self._tensors = captured
    self._nps, self._ptrs, self._bytes = [], [], []
    for t in captured:
      np_t = np.empty(t.shape, dtype=np.float16 if t.dtype == dtypes.float16 else np.float32)
      buf = t.uop.buffer
      self._nps.append(np_t)
      self._ptrs.append(int(buf.get_buf("CUDA")))
      self._bytes.append(buf.nbytes)
      assert buf.nbytes == np_t.nbytes, (t.shape, t.dtype, buf.nbytes, np_t.nbytes)
    in_buf = self._input.uop.buffer
    self._input_ptr, self._input_bytes = int(in_buf.get_buf("CUDA")), in_buf.nbytes
    assert self._input_bytes == int(np.prod(self._input_shape)) * 4

  def __call__(self, input_np:np.ndarray|None=None, copy:bool=True, copy_outs:bool=True):
    cuda, check = self._cuda, self._check
    if input_np is not None:
      arr = np.ascontiguousarray(input_np, dtype=np.float32)
      if arr.shape != self._input_shape:
        raise ValueError(f"input shape {arr.shape} does not match captured input shape {self._input_shape}")
      check(cuda.cuMemcpyHtoDAsync_v2(self._input_ptr, arr.ctypes.data, self._input_bytes, self._stream))
    check(cuda.cuGraphLaunch(self._graph_exec, self._stream))
    check(cuda.cuStreamSynchronize(self._stream))
    if not copy_outs: return self._nps
    if copy:
      return tuple(np.empty(0, dtype=a.dtype) for a in self._nps) if False else tuple(self._copy_out(i) for i in range(len(self._nps)))
    for i in range(len(self._nps)):
      check(cuda.cuMemcpyDtoH_v2(self._nps[i].ctypes.data, self._ptrs[i], self._bytes[i]))
    return tuple(self._nps)

  def _copy_out(self, i:int):
    arr = self._nps[i]
    out = np.empty_like(arr)
    self._check(self._cuda.cuMemcpyDtoH_v2(out.ctypes.data, self._ptrs[i], self._bytes[i]))
    return out
