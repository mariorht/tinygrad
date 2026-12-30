"""Pure NumPy + custom C/OpenMP AVX2 CPU execution path for RF-DETR inference.

The fast path uses a small runtime-compiled C/OpenMP kernel library (prepacked
AVX2 SGEMM with fused bias/GELU/ReLU/SiLU/residual epilogues, fused flash-style
multi-head attention, LayerNorm, im2col, depthwise conv, bilinear resize and
deformable sampling).  OpenBLAS is only used as an optional fallback when the C
kernel library cannot be built.
"""
from __future__ import annotations

import math
import numpy as np
from tinygrad.helpers import prod

from extra.models import rfdetr as core
from extra.models.rfdetr_cpu_kernels import load_kernels


def _silu_inplace(x: np.ndarray) -> np.ndarray:
  # x / (1 + exp(-x)); exp in-place to keep allocation low
  e = np.negative(x, dtype=np.float32)
  np.exp(e, out=e)
  e += np.float32(1.0)
  np.divide(x, e, out=x)
  return x


class _Ctx:
  def __init__(self, model):
    self.model = model
    self.cfg = model.cfg
    self.kern = load_kernels()
    self.gemm = None
    self.batch_gemm = None
    self._openblas_ready = False
    self.use_custom_gemm = self.kern is not None and getattr(self.kern, "gemm_f32", None) is not None
    cache = getattr(model, "_cpu_np_cache", None)
    if cache is None:
      cache = {}
      model._cpu_np_cache = cache
    self.cache = cache
    self.packed = getattr(model, "_cpu_packed_cache", None)
    if self.packed is None:
      self.packed = {}
      model._cpu_packed_cache = self.packed

  def ensure_openblas(self) -> None:
    if self._openblas_ready: return
    self._openblas_ready = True
    self.gemm = core._openblas_sgemm()
    if (lib := core._OPENBLAS_LIB) is not None:
      for sym in ("scipy_cblas_sgemm_batch_strided", "cblas_sgemm_batch_strided"):
        fb = getattr(lib, sym, None)
        if fb is not None:
          fb.restype = None
          fb.argtypes = [core.ctypes.c_int, core.ctypes.c_int, core.ctypes.c_int, core.ctypes.c_int, core.ctypes.c_int,
                         core.ctypes.c_int, core.ctypes.c_float, core.ctypes.c_void_p, core.ctypes.c_int, core.ctypes.c_int,
                         core.ctypes.c_void_p, core.ctypes.c_int, core.ctypes.c_int, core.ctypes.c_float, core.ctypes.c_void_p,
                         core.ctypes.c_int, core.ctypes.c_int, core.ctypes.c_int]
          self.batch_gemm = fb
          break

  def workspace(self, n: int) -> np.ndarray:
    ws = getattr(self.model, "_rfdetr_cpu_ws", None)
    if ws is None or ws.size < n:
      ws = np.empty(n, dtype=np.float32)
      self.model._rfdetr_cpu_ws = ws
    return ws

  def np(self, t):
    key = id(t)
    hit = self.cache.get(key)
    if hit is not None and hit[0] is t:
      return hit[1]
    t2, arr = core._cpu_arr(t)
    self.cache[key] = (t2, arr)
    return arr

  def packed_weight(self, w: np.ndarray) -> np.ndarray:
    key = id(w)
    hit = self.packed.get(key)
    K, N = w.shape
    if hit is not None and hit[0] is w and hit[1].shape[1] == K and hit[1].shape[0] * 16 >= N:
      return hit[1]
    if not w.flags.c_contiguous: w = np.ascontiguousarray(w)
    Np = (N + 15) & ~15
    wpad = np.zeros((K, Np), dtype=np.float32)
    wpad[:, :N] = w
    wp = np.ascontiguousarray(wpad.reshape(K, Np // 16, 16).transpose(1, 0, 2))
    self.packed[key] = (w, wp)
    return wp

  def linear(self, x: np.ndarray, weight, bias=None, act: str | None = None, residual: np.ndarray | None = None) -> np.ndarray:
    w = self.np(weight) if not isinstance(weight, np.ndarray) else weight
    x = np.asarray(x)
    lead = x.shape[:-1]
    K, N = w.shape[0], w.shape[1]
    rows = prod(lead) if lead else 1
    x2 = x.reshape(rows, K)
    if not x2.flags.c_contiguous: x2 = np.ascontiguousarray(x2)
    b = (self.np(bias) if not isinstance(bias, np.ndarray) else bias) if bias is not None else None
    if b is not None and not b.flags.c_contiguous: b = np.ascontiguousarray(b)
    r = None
    if residual is not None:
      r = residual.reshape(rows, N)
      if not r.flags.c_contiguous: r = np.ascontiguousarray(r)
    if self.use_custom_gemm:
      wp = self.packed_weight(w)
      out = np.empty((rows, N), dtype=np.float32)
      act_code = 0 if act is None else {"gelu": 1, "relu": 2, "silu": 3}[act]
      self.kern.gemm_f32(x2.ctypes.data, wp.ctypes.data,
                         b.ctypes.data if b is not None else 0,
                         r.ctypes.data if r is not None else 0, out.ctypes.data,
                         rows, N, K, K, N, act_code, int(b is not None), int(r is not None), N)
      return out.reshape(*lead, N)
    self.ensure_openblas()
    out = np.empty((rows, N), dtype=np.float32)
    core._cblas_sgemm_into(self.gemm, x2, w, out, False)
    kern = self.kern
    if kern is not None:
      if b is not None:
        if not b.flags.c_contiguous: b = np.ascontiguousarray(b)
        if act is None:
          if r is not None: kern.bias_add_res(out.ctypes.data, b.ctypes.data, r.ctypes.data, rows, N)
          else: kern.bias_add(out.ctypes.data, b.ctypes.data, rows, N)
        elif act == "gelu":
          if r is not None: kern.gelu_bias_res(out.ctypes.data, b.ctypes.data, r.ctypes.data, rows, N)
          else: kern.gelu_bias(out.ctypes.data, b.ctypes.data, rows, N)
        elif act == "relu":
          if r is not None: kern.relu_bias_res(out.ctypes.data, b.ctypes.data, r.ctypes.data, rows, N)
          else: kern.relu_bias(out.ctypes.data, b.ctypes.data, rows, N)
        elif act == "silu":
          if r is not None: kern.silu_bias_res(out.ctypes.data, b.ctypes.data, r.ctypes.data, rows, N)
          else: kern.silu_bias(out.ctypes.data, b.ctypes.data, rows, N)
        else: raise ValueError(f"unsupported activation {act}")
      else:
        if act == "gelu": kern.gelu_inplace(out.ctypes.data, rows * N)
        elif act == "relu": kern.relu_inplace(out.ctypes.data, rows * N)
        elif act == "silu": kern.silu_inplace(out.ctypes.data, rows * N)
        elif act is not None: raise ValueError(f"unsupported activation {act}")
        if r is not None: kern.res_add(out.ctypes.data, r.ctypes.data, rows * N)
    else:
      if b is not None: out += b
      if act == "gelu": out[...] = core._gelu_cpu_np(out)
      elif act == "relu": np.maximum(out, np.float32(0.0), out=out)
      elif act == "silu": _silu_inplace(out)
      if r is not None: out += r
    return out.reshape(*lead, N)

  def layernorm(self, x: np.ndarray, norm) -> np.ndarray:
    w = self.np(norm.weight)
    b = self.np(norm.bias)
    eps = getattr(norm, "eps", 1e-6)
    x = np.asarray(x)
    lead = x.shape[:-1]
    N = x.shape[-1]
    rows = prod(lead) if lead else 1
    x2 = x.reshape(rows, N)
    if not x2.flags.c_contiguous: x2 = np.ascontiguousarray(x2)
    if self.kern is not None:
      if not w.flags.c_contiguous: w = np.ascontiguousarray(w)
      if not b.flags.c_contiguous: b = np.ascontiguousarray(b)
      out = np.empty((rows, N), dtype=np.float32)
      self.kern.layernorm_f32(x2.ctypes.data, w.ctypes.data, b.ctypes.data, out.ctypes.data, rows, N, float(eps))
      return out.reshape(*lead, N)
    mean = x2.mean(axis=-1, keepdims=True)
    d = x2 - mean
    var = (d * d).mean(axis=-1, keepdims=True)
    out = d / np.sqrt(var + np.float32(eps)) * w + b
    return out.reshape(*lead, N)

  def mlp(self, x: np.ndarray, mlp, act: str = "relu") -> np.ndarray:
    for i, layer in enumerate(mlp.layers):
      x = self.linear(x, layer.weight, layer.bias, act=(act if i < len(mlp.layers) - 1 else None))
    return x

  def linear_layer(self, x: np.ndarray, layer, act: str | None = None, residual: np.ndarray | None = None) -> np.ndarray:
    return self.linear(x, layer.weight, layer.bias, act=act, residual=residual)

  def batched_matmul(self, a: np.ndarray, b: np.ndarray, trans_b: bool = False, alpha: float = 1.0) -> np.ndarray:
    self.ensure_openblas()
    a = np.asarray(a); b = np.asarray(b)
    if self.gemm is None:
      out = np.matmul(a, np.swapaxes(b, -1, -2) if trans_b else b)
      if alpha != 1.0: out = out * np.float32(alpha)
      return out.astype(np.float32, copy=False)
    lead = a.shape[:-2]
    batch = prod(lead) if lead else 1
    M, K = a.shape[-2], a.shape[-1]
    N = b.shape[-2] if trans_b else b.shape[-1]
    a2 = a if a.flags.c_contiguous else np.ascontiguousarray(a)
    b2 = b if b.flags.c_contiguous else np.ascontiguousarray(b)
    a2 = a2.reshape(batch, M, K)
    b2 = b2.reshape(batch, N, K) if trans_b else b2.reshape(batch, K, N)
    out = np.empty((batch, M, N), dtype=np.float32)
    if batch > 1 and self.batch_gemm is not None:
      self.batch_gemm(101, 111, 112 if trans_b else 111, M, N, K, float(alpha),
                      a2.ctypes.data, K, M * K, b2.ctypes.data, K if trans_b else N,
                      (N * K if trans_b else K * N), 0.0, out.ctypes.data, N, M * N, batch)
    else:
      for i in range(batch):
        core._cblas_sgemm_into(self.gemm, a2[i], b2[i], out[i], trans_b)
      if alpha != 1.0: out *= np.float32(alpha)
    return out.reshape(*lead, M, N)

  def softmax_inplace(self, z: np.ndarray, scale: float = 1.0) -> np.ndarray:
    if self.kern is not None:
      if not z.flags.c_contiguous: z = np.ascontiguousarray(z)
      cols = z.shape[-1]
      rows = z.size // cols
      self.kern.softmax_inplace(z.ctypes.data, rows, cols, float(scale))
      return z
    if scale != 1.0: z *= np.float32(scale)
    z -= z.max(axis=-1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=-1, keepdims=True)
    return z

  def sine_freqs(self, dim: int) -> np.ndarray:
    return self.np(core._sine_frequencies(dim))

  def gen_sineembed(self, pos: np.ndarray, dim: int) -> np.ndarray:
    scale = np.float32(2 * math.pi)
    dim_t = self.sine_freqs(dim)
    def embed(coord):
      angle = (coord * scale)[..., None] / dim_t
      return np.stack((np.sin(angle[..., 0::2]), np.cos(angle[..., 1::2])), axis=-1).reshape(*coord.shape, dim).astype(np.float32, copy=False)
    # order y, x, w, h (pos is cx, cy, w, h)
    return np.concatenate((embed(pos[..., 1]), embed(pos[..., 0]), embed(pos[..., 2]), embed(pos[..., 3])), axis=-1)

  def patch_embed(self, pixel_values: np.ndarray, pe) -> np.ndarray:
    B, C, H, W = pixel_values.shape
    ps = self.cfg.patch_size
    nh, nw = H // ps, W // ps
    x = pixel_values.reshape(B, C, nh, ps, nw, ps).transpose(0, 2, 4, 1, 3, 5).reshape(B, nh * nw, C * ps * ps)
    w = self.np(pe._w)
    b = self.np(pe._b) if pe._b is not None else None
    return self.linear(x, w, b)

  def window_embeddings(self, pixel_values: np.ndarray, emb) -> np.ndarray:
    cfg = self.cfg
    B = pixel_values.shape[0]
    num_h = num_w = cfg.resolution // cfg.patch_size
    x = self.patch_embed(pixel_values, emb.patch_embeddings)
    cls = self.np(emb.cls_token)
    x = np.concatenate((np.broadcast_to(cls, (B, 1, cls.shape[-1])), x), axis=1)
    x = x + self.np(emb.position_embeddings)
    nw = cfg.num_windows
    if nw > 1:
      hp, wp = num_h // nw, num_w // nw
      cls_with_pos = x[:, :1]
      pix = x[:, 1:].reshape(B, num_h, num_w, cfg.hidden_size)
      pix = pix.reshape(B * nw, hp, nw, wp, cfg.hidden_size).transpose(0, 2, 1, 3, 4).reshape(B * nw * nw, hp * wp, cfg.hidden_size)
      cls_with_pos = np.broadcast_to(cls_with_pos[:, None], (B, nw * nw, 1, cfg.hidden_size)).reshape(B * nw * nw, 1, cfg.hidden_size)
      x = np.concatenate((cls_with_pos, pix), axis=1)
    if cfg.num_register_tokens > 0:
      reg = np.broadcast_to(self.np(emb.register_tokens), (x.shape[0], cfg.num_register_tokens, cfg.hidden_size))
      x = np.concatenate((x[:, :1], reg, x[:, 1:]), axis=1)
    return np.ascontiguousarray(x)

  def dino_self_attention(self, x: np.ndarray, attn) -> np.ndarray:
    M, N, C = x.shape
    H, D = attn.num_heads, attn.head_dim
    if self.kern is not None and getattr(self.kern, "fused_attention_qkv", None) is not None and D in (32, 64) and C == H * D:
      qkv = self.linear(x, attn._w, None)
      bias = self.np(attn._b)
      if not bias.flags.c_contiguous: bias = np.ascontiguousarray(bias)
      out = np.empty((M, N, C), dtype=np.float32)
      Np = (N + 15) & ~15
      ws = self.workspace(2 * M * H * Np * D)
      self.kern.fused_attention_qkv(qkv.ctypes.data, bias.ctypes.data, out.ctypes.data, ws.ctypes.data,
                                    M, N, C, H, D, float(1.0 / math.sqrt(D)))
      return out
    if self.kern is not None:
      qkv = self.linear(x, attn._w, None)
      bias = self.np(attn._b)
      if not bias.flags.c_contiguous: bias = np.ascontiguousarray(bias)
      q = np.empty((M, H, N, D), dtype=np.float32)
      kk = np.empty((M, H, N, D), dtype=np.float32)
      v = np.empty((M, H, N, D), dtype=np.float32)
      self.kern.split_qkv(qkv.ctypes.data, bias.ctypes.data, q.ctypes.data, kk.ctypes.data, v.ctypes.data, M, N, H, D)
      scale = 1.0 / math.sqrt(D)
      scores = self.batched_matmul(q, kk, trans_b=True, alpha=scale)
      p = self.softmax_inplace(scores, scale=1.0)
      out = self.batched_matmul(p, v)
      merged = np.empty((M, N, C), dtype=np.float32)
      self.kern.merge_heads(out.ctypes.data, merged.ctypes.data, M, N, H, D)
      return merged
    qkv = self.linear(x, attn._w, attn._b)
    q = np.ascontiguousarray(qkv[:, :, :C].reshape(M, N, H, D).transpose(0, 2, 1, 3))
    kk = np.ascontiguousarray(qkv[:, :, C:2 * C].reshape(M, N, H, D).transpose(0, 2, 1, 3))
    v = np.ascontiguousarray(qkv[:, :, 2 * C:].reshape(M, N, H, D).transpose(0, 2, 1, 3))
    scores = self.batched_matmul(q, kk, trans_b=True, alpha=1.0 / math.sqrt(D))
    p = self.softmax_inplace(scores, scale=1.0)
    out = self.batched_matmul(p, v)
    return np.ascontiguousarray(out.transpose(0, 2, 1, 3)).reshape(M, N, C)

  def dino_layer(self, h: np.ndarray, layer, full_attn: bool, B: int, nw2: int) -> np.ndarray:
    shortcut = h
    if full_attn:
      bw, tok, c = h.shape
      h = h.reshape(B, nw2 * tok, c)
    res = shortcut.reshape(h.shape)
    xn = self.layernorm(h, layer.norm1)
    a = self.dino_self_attention(xn, layer.attention.attention)
    attn = self.linear_layer(a, layer.attention.output.dense, residual=res)
    if full_attn:
      attn = attn.reshape(shortcut.shape)
    yn = self.layernorm(attn, layer.norm2)
    m = self.linear_layer(yn, layer.mlp.fc1, act="gelu")
    m = self.linear_layer(m, layer.mlp.fc2, residual=attn)
    return m

  def encoder(self, pixel_values: np.ndarray, backbone):
    cfg = self.cfg
    enc = backbone.encoder.encoder  # Dinov2BackboneModel
    nw = cfg.num_windows
    B = pixel_values.shape[0]
    nw2 = nw * nw
    h = self.window_embeddings(pixel_values, enc.embeddings)
    num_h = num_w = cfg.resolution // cfg.patch_size
    wanted = set(cfg.out_feature_indexes)
    window_blocks = cfg.window_block_indexes
    feats = []
    for i, layer in enumerate(enc.encoder.layer):
      h = self.dino_layer(h, layer, full_attn=(i not in window_blocks), B=B, nw2=nw2)
      if (i + 1) in wanted:
        x = self.layernorm(h, enc.layernorm)[:, cfg.num_register_tokens + 1:]
        tokens = x.shape[1]
        hp, wp = num_h // nw, num_w // nw
        if nw > 1:
          # x: (B*nw*nw, hp*wp, C) -> NHWC grid
          x = x.reshape(B, nw, nw, hp, wp, cfg.hidden_size).transpose(0, 1, 3, 2, 4, 5).reshape(B, num_h, num_w, cfg.hidden_size)
        else:
          x = x.reshape(B, num_h, num_w, cfg.hidden_size)
        feats.append(x)
    return feats

  def convx_nhwc(self, x: np.ndarray, cv) -> np.ndarray:
    B, H, W, C = x.shape
    w = self.np(cv._w)
    out_c = w.shape[1]
    if w.shape[0] == C:
      xm = x.reshape(B * H * W, C)
    elif self.kern is not None:
      xc = np.ascontiguousarray(x)
      xm = np.empty((B * H * W, 9 * C), dtype=np.float32)
      self.kern.im2col_3x3_nhwc(xc.ctypes.data, xm.ctypes.data, B, H, W, C)
    else:
      xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
      patches = np.concatenate([xp[:, i:i + H, j:j + W, :] for i in range(3) for j in range(3)], axis=-1)
      xm = patches.reshape(B * H * W, 9 * C)
    y = self.linear(xm, w, None).reshape(B, H, W, out_c)
    if cv.bn is not None:
      y = self.layernorm(y, cv.bn)
    if cv.act == "silu":
      if self.kern is not None: self.kern.silu_inplace(y.ctypes.data, y.size)
      else: y = _silu_inplace(y)
    elif cv.act == "relu":
      if self.kern is not None: self.kern.relu_inplace(y.ctypes.data, y.size)
      else: np.maximum(y, np.float32(0.0), out=y)
    else:
      raise ValueError(f"unsupported activation {cv.act}")
    return y

  def c2f_nhwc(self, x: np.ndarray, c2f) -> np.ndarray:
    y = self.convx_nhwc(x, c2f.cv1)
    outs = [y[..., :c2f.c], y[..., c2f.c:]]
    for m in c2f.m:
      out = self.convx_nhwc(outs[-1], m.cv1)
      out = self.convx_nhwc(out, m.cv2)
      out = outs[-1] + out if m.add else out
      outs.append(out)
    return self.convx_nhwc(np.concatenate(outs, axis=-1), c2f.cv2)

  def projector(self, feats: list[np.ndarray], backbone) -> np.ndarray:
    # P4-only projector (all current configs): concat 4 levels, C2f, channel LayerNorm
    x = np.concatenate(feats, axis=-1)  # NHWC
    stage = backbone.projector.stages[0]
    y = self.c2f_nhwc(x, stage[0])
    return self.layernorm(y, stage[1])

  def deform_sample(self, value: np.ndarray, grids: np.ndarray, aw: np.ndarray, B: int, Lq: int, C: int, H: int, hd: int, h: int, w: int, np_: int) -> np.ndarray:
    if self.kern is not None:
      v = np.ascontiguousarray(value); g = np.ascontiguousarray(grids); a = np.ascontiguousarray(aw)
      out = np.empty((B, Lq, C), dtype=np.float32)
      self.kern.deform_sample_f32(v.ctypes.data, g.ctypes.data, a.ctypes.data, out.ctypes.data,
                                  B, Lq, H, hd, h, w, np_)
      return out
    vals = value.reshape(B, h, w, H, hd)
    gx, gy = grids[..., 0], grids[..., 1]
    ix = ((gx + np.float32(1.0)) * np.float32(w) - np.float32(1.0)) * np.float32(0.5)
    iy = ((gy + np.float32(1.0)) * np.float32(h) - np.float32(1.0)) * np.float32(0.5)
    ix0f, iy0f = np.floor(ix), np.floor(iy)
    wx1, wy1 = ix - ix0f, iy - iy0f
    wx0, wy0 = np.float32(1.0) - wx1, np.float32(1.0) - wy1
    ix0, iy0 = ix0f.astype(np.int32), iy0f.astype(np.int32)
    b_idx = np.arange(B)[:, None, None, None]
    h_idx = np.arange(H)[None, None, :, None]
    acc = np.zeros((B, Lq, H, np_, hd), dtype=np.float32)
    for dy, wy in ((0, wy0), (1, wy1)):
      for dx, wx in ((0, wx0), (1, wx1)):
        ixc, iyc = ix0 + dx, iy0 + dy
        valid = (ixc >= 0) & (ixc < w) & (iyc >= 0) & (iyc < h)
        if not valid.any(): continue
        yc, xc = np.clip(iyc, 0, h - 1), np.clip(ixc, 0, w - 1)
        gathered = vals[b_idx, yc, xc, h_idx, :]
        acc += np.where(valid[..., None], gathered * (wx * wy)[..., None], np.float32(0.0))
    return (acc * aw[..., None]).sum(axis=3).reshape(B, Lq, C)

  def mha(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, attn) -> np.ndarray:
    B, N, C = q.shape
    H, hd = attn.num_heads, C // attn.num_heads
    if self.kern is not None and getattr(self.kern, "fused_attention_qkv", None) is not None and hd in (32, 64) and C == H * hd:
      yqk = self.linear(q, attn._wqk, None)
      yv = self.linear(v, attn._wv, None)
      bqk = self.np(attn._bqk); bv = self.np(attn._bv)
      if not bqk.flags.c_contiguous: bqk = np.ascontiguousarray(bqk)
      if not bv.flags.c_contiguous: bv = np.ascontiguousarray(bv)
      qkv = np.empty((B, N, 3 * C), dtype=np.float32)
      qkv[:, :, :2 * C] = yqk
      qkv[:, :, 2 * C:] = yv
      bias3 = np.empty(3 * C, dtype=np.float32)
      bias3[:2 * C] = bqk
      bias3[2 * C:] = bv
      out = np.empty((B, N, C), dtype=np.float32)
      Np = (N + 15) & ~15
      ws = self.workspace(2 * B * H * Np * hd)
      self.kern.fused_attention_qkv(qkv.ctypes.data, bias3.ctypes.data, out.ctypes.data, ws.ctypes.data,
                                    B, N, C, H, hd, float(1.0 / math.sqrt(hd)))
      return self.linear_layer(out, attn.out_proj)
    if self.kern is not None:
      yqk = self.linear(q, attn._wqk, None)
      yv = self.linear(v, attn._wv, None)
      bqk = self.np(attn._bqk); bv = self.np(attn._bv)
      if not bqk.flags.c_contiguous: bqk = np.ascontiguousarray(bqk)
      if not bv.flags.c_contiguous: bv = np.ascontiguousarray(bv)
      qp = np.empty((B, H, N, hd), dtype=np.float32)
      kp = np.empty((B, H, N, hd), dtype=np.float32)
      vp = np.empty((B, H, N, hd), dtype=np.float32)
      self.kern.split_qkv_mha(yqk.ctypes.data, yv.ctypes.data, bqk.ctypes.data, bv.ctypes.data,
                              qp.ctypes.data, kp.ctypes.data, vp.ctypes.data, B, N, H, hd)
    else:
      yqk = self.linear(q, attn._wqk, attn._bqk)
      yv = self.linear(v, attn._wv, attn._bv)
      qp = np.ascontiguousarray(yqk[:, :, :C].reshape(B, N, H, hd).transpose(0, 2, 1, 3))
      kp = np.ascontiguousarray(yqk[:, :, C:2 * C].reshape(B, N, H, hd).transpose(0, 2, 1, 3))
      vp = np.ascontiguousarray(yv.reshape(B, N, H, hd).transpose(0, 2, 1, 3))
    scores = self.batched_matmul(qp, kp, trans_b=True, alpha=1.0 / math.sqrt(hd))
    p = self.softmax_inplace(scores, scale=1.0)
    out = self.batched_matmul(p, vp)
    if self.kern is not None:
      merged = np.empty((B, N, C), dtype=np.float32)
      self.kern.merge_heads(out.ctypes.data, merged.ctypes.data, B, N, H, hd)
      out = merged
    else:
      out = np.ascontiguousarray(out.transpose(0, 2, 1, 3)).reshape(B, N, C)
    return self.linear_layer(out, attn.out_proj)

  def deform_attn(self, query: np.ndarray, reference_points: np.ndarray, input_flatten: np.ndarray, spatial_shapes: list[tuple[int, int]], attn) -> np.ndarray:
    B, Lq, C = query.shape
    Lin = input_flatten.shape[1]
    H, L, np_ = attn.n_heads, attn.n_levels, attn.n_points
    hd = C // H
    assert L == 1 and sum(h * w for h, w in spatial_shapes) == Lin
    value = self.linear(input_flatten, attn.value_proj.weight, attn.value_proj.bias)
    aw = self.linear(query, attn.attention_weights.weight, attn.attention_weights.bias).reshape(B, Lq, H, L * np_)
    self.softmax_inplace(aw)
    offsets = self.linear(query, attn.sampling_offsets.weight, attn.sampling_offsets.bias).reshape(B, Lq, H, L, np_, 2)
    rp = reference_points[:, :, None, :, None, :]  # B,Lq,1,Lref,1,4
    sampling_locations = rp[..., :2] + offsets / np.float32(np_) * rp[..., 2:] * np.float32(0.5)
    h, w = spatial_shapes[0]
    grids = (np.float32(2.0) * sampling_locations - np.float32(1.0)).reshape(B, Lq, H, np_, 2)
    aw = np.ascontiguousarray(aw.reshape(B, Lq, H, np_))
    out = self.deform_sample(value, grids, aw, B, Lq, C, H, hd, h, w, np_)
    return self.linear(out, attn.output_proj.weight, attn.output_proj.bias)

  def transformer(self, memory: np.ndarray, spatial_shapes_hw, model) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cfg = self.cfg
    tr = model.transformer
    B, hw, C = memory.shape
    h, w = spatial_shapes_hw
    proposals_c, all_valid, valid_mask = core._cached_proposals(h, w)
    proposals = self.np(proposals_c).reshape(1, h * w, 4)
    if all_valid:
      proposals_b = np.broadcast_to(proposals, (B, h * w, 4))
      output_memory = memory
    else:
      vm = self.np(valid_mask)
      proposals_b = np.where(vm, np.broadcast_to(proposals, (B, h * w, 4)), np.float32(0.0))
      output_memory = np.where(vm, memory, np.float32(0.0))
    prenorm = self.linear_layer(output_memory, tr.enc_output[0])
    normed = self.layernorm(prenorm, tr.enc_output_norm[0])
    enc_logits = self.linear_layer(normed, tr.enc_out_class_embed[0])
    scores = enc_logits.max(axis=-1)  # B, hw
    topk = min(cfg.num_queries, h * w)
    # descending by score, ties by lower index (stable sort of negated scores)
    idx = np.argsort(-scores, axis=-1, kind="stable")[:, :topk]
    b_idx = np.arange(B)[:, None]
    prenorm_sel = prenorm[b_idx, idx]
    proposals_sel = proposals_b[b_idx, idx]
    memory_ts = self.layernorm(prenorm_sel, tr.enc_output_norm[0])
    delta = self.mlp(memory_ts, tr.enc_out_bbox_embed[0])
    cxcy = delta[..., :2] * proposals_sel[..., 2:] + proposals_sel[..., :2]
    wh_box = np.exp(delta[..., 2:]) * proposals_sel[..., 2:]
    refpoint_embed_ts = np.concatenate((cxcy, wh_box), axis=-1)
    qw = self.np(model.query_feat.weight)[:topk]
    rw = self.np(model.refpoint_embed.weight)[:topk]
    tgt = np.broadcast_to(qw.reshape(1, topk, C), (B, topk, C))
    ref_l = np.broadcast_to(rw.reshape(1, topk, 4), (B, topk, 4))
    if cfg.bbox_reparam:
      ref_cxcy = ref_l[..., :2] * refpoint_embed_ts[..., 2:] + refpoint_embed_ts[..., :2]
      ref_wh = np.exp(ref_l[..., 2:]) * refpoint_embed_ts[..., 2:]
      refpoints_unsigmoid = np.concatenate((ref_cxcy, ref_wh), axis=-1)
    else:
      refpoints_unsigmoid = ref_l + refpoint_embed_ts

    dec = tr.decoder
    query_pos = self.mlp(self.gen_sineembed(refpoints_unsigmoid, cfg.hidden_dim // 2), dec.ref_point_head)
    refpoints_input = refpoints_unsigmoid[:, :, None]
    output = tgt
    for layer in dec.layers:
      q = k = output + query_pos
      sa = self.mha(q, k, output, layer.self_attn)
      output = self.layernorm(output + sa, layer.norm1)
      ca = self.deform_attn(output + query_pos, refpoints_input, memory, [(h, w)], layer.cross_attn)
      output = self.layernorm(output + ca, layer.norm2)
      ff = self.linear_layer(output, layer.linear1, act="relu")
      ff = self.linear_layer(ff, layer.linear2)
      output = self.layernorm(output + ff, layer.norm3)
    if dec.norm is not None:
      output = self.layernorm(output, dec.norm)
    hs = output
    outputs_class = self.linear_layer(hs, model.class_embed)
    coord_delta = self.mlp(hs, model.bbox_embed)
    refs = refpoints_unsigmoid
    if cfg.bbox_reparam:
      out_cxcy = coord_delta[..., :2] * refs[..., 2:] + refs[..., :2]
      out_wh = np.exp(coord_delta[..., 2:]) * refs[..., 2:]
      outputs_coord = np.concatenate((out_cxcy, out_wh), axis=-1)
    else:
      outputs_coord = 1.0 / (1.0 + np.exp(-(coord_delta + refs)))
    return outputs_class, outputs_coord, hs

  def interpolate_nhwc(self, x: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    B, H, W, C = x.shape
    if self.kern is not None and getattr(self.kern, "bilinear_nhwc", None) is not None and x.flags.c_contiguous:
      out = np.empty((B, out_h, out_w, C), dtype=np.float32)
      self.kern.bilinear_nhwc(x.ctypes.data, out.ctypes.data, B, H, W, out_h, out_w, C)
      return out
    ys = (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * np.float32(H / out_h) - np.float32(0.5)
    xs = (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * np.float32(W / out_w) - np.float32(0.5)
    ys = np.maximum(ys, np.float32(0.0)); xs = np.maximum(xs, np.float32(0.0))
    y0 = np.minimum(np.floor(ys).astype(np.int64), H - 1); x0 = np.minimum(np.floor(xs).astype(np.int64), W - 1)
    y1 = np.minimum(y0 + 1, H - 1); x1 = np.minimum(x0 + 1, W - 1)
    wy = (ys - y0).astype(np.float32); wx = (xs - x0).astype(np.float32)
    vx = x[:, :, x0, :] * (np.float32(1.0) - wx)[None, None, :, None] + x[:, :, x1, :] * wx[None, None, :, None]
    return vx[:, y0, :, :] * (np.float32(1.0) - wy)[None, :, None, None] + vx[:, y1, :, :] * wy[None, :, None, None]

  def seg_head(self, spatial_nhwc: np.ndarray, query_features: np.ndarray, seg) -> np.ndarray:
    th = self.cfg.resolution // seg.downsample_ratio
    tw = th
    x = self.interpolate_nhwc(spatial_nhwc, th, tw)
    for block in seg.blocks:
      w = self.np(block._dw_wt)
      b = self.np(block.dwconv.bias)
      B, H, W, C = x.shape
      if self.kern is not None and getattr(self.kern, "dwconv3x3_nhwc", None) is not None and C % 8 == 0:
        xc = np.ascontiguousarray(x)
        y = np.empty_like(xc)
        self.kern.dwconv3x3_nhwc(xc.ctypes.data, w.ctypes.data, b.ctypes.data, y.ctypes.data, B, H, W, C)
      else:
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
        y = np.zeros_like(x)
        for i in range(9):
          kh, kw = i // 3, i % 3
          y += xp[:, kh:kh + H, kw:kw + W, :] * w[i]
        y += b
      y = self.layernorm(y, block.norm)
      y = self.linear(y, block.pwconv1.weight, block.pwconv1.bias, act="gelu", residual=x)
      x = y
    B, H, W, C = x.shape
    xm = x.reshape(B * H * W, C)
    if seg.spatial_features_proj is not None:
      sp_w = self.np(seg._spatial_w); sp_b = self.np(seg._spatial_b)
      y = self.linear(xm, sp_w, sp_b)
      sp = y.reshape(B, H, W, seg.interaction_dim)
    else:
      sp = x
    qf = query_features
    qb = seg.query_features_block
    inp = qf
    qf = self.layernorm(qf, qb.norm_in)
    qf = self.linear(qf, qb.layers[0].weight, qb.layers[0].bias, act="gelu")
    qf = self.linear(qf, qb.layers[2].weight, qb.layers[2].bias)
    qf = qf + inp
    if seg.query_features_proj is not None:
      qf = self.linear_layer(qf, seg.query_features_proj)
    if self.kern is not None and getattr(self.kern, "gemm_bt_f32", None) is not None:
      Q = qf.shape[1]
      HW = H * W
      qf = np.ascontiguousarray(qf)
      sp = np.ascontiguousarray(sp)
      masks = np.empty((B, Q, HW), dtype=np.float32)
      bias_arr = self.np(seg.bias)
      bias_scalar = float(bias_arr.reshape(-1)[0])
      for bi in range(B):
        self.kern.gemm_bt_f32(qf[bi].ctypes.data, sp[bi].ctypes.data, masks[bi].ctypes.data,
                              Q, HW, C, C, C, HW, bias_scalar)
      return masks.reshape(B, Q, H, W)
    sp_t = np.ascontiguousarray(sp.reshape(B, H * W, C).transpose(0, 2, 1))
    masks = self.batched_matmul(qf, sp_t).reshape(B, qf.shape[1], H, W)
    return masks + self.np(seg.bias)


def forward_cpu_numpy(model, pixel_values) -> dict:
  ctx = getattr(model, "_cpu_ctx", None)
  if ctx is None or ctx.cache is not getattr(model, "_cpu_np_cache", None):
    ctx = _Ctx(model)
    model._cpu_ctx = ctx
  x_t, xn = core._cpu_arr(pixel_values)  # keep input tensor alive while NumPy view is used
  if xn.ndim != 4 or xn.dtype != np.float32:
    raise ValueError("CPU fast path expects NCHW float32 input")
  backbone = model.backbone[0]
  feats = ctx.encoder(xn, backbone)
  proj = ctx.projector(feats, backbone)  # NHWC (B, gh, gw, hidden_dim)
  B, gh, gw, C = proj.shape
  memory = np.ascontiguousarray(proj.reshape(B, gh * gw, C))
  logits, boxes, hs = ctx.transformer(memory, (gh, gw), model)
  out = {"pred_logits": core._cpu_from_numpy(logits), "pred_boxes": core._cpu_from_numpy(boxes)}
  if model.cfg.segmentation_head:
    masks = ctx.seg_head(proj, hs, model.segmentation_head)
    out["pred_masks"] = core._cpu_from_numpy(masks)
  return out
