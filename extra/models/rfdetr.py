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
Nano / Small / Medium / Large / XLarge / 2XLarge at their native resolutions, unpadded inference batches, P4 projector, and
the instance segmentation head (ConvNeXt depthwise blocks + query MLP + mask einsum) with
mask postprocessing. Not implemented yet: other resolutions (positional grid interpolation),
P3/P5 projector scales, Base/Large-Deprecated (patch 14), keypoint heads, training.

Reference: https://github.com/roboflow/rf-detr (Apache-2.0)
"""
from __future__ import annotations

import ctypes, ctypes.util, functools, math, os
from dataclasses import dataclass

import numpy as np

from tinygrad import Tensor, dtypes
from tinygrad.dtype import DType, AddrSpace
from tinygrad.helpers import fetch, prod
from tinygrad.nn import Conv2d, Embedding, LayerNorm
from tinygrad.nn.state import get_state_dict, load_state_dict, safe_load
from tinygrad.uop.ops import UOp, Ops, KernelInfo, AxisType
from extra.models import rfdetr_fp16_kernels as _RK

def _use_rfdetr_wmma(x:Tensor) -> bool:
  return os.environ.get("RFDETR_WMMA", "1") != "0" and _RK.rfdetr_wmma_supported(x)

# ---------------------------------------------------------------------------
# Optimized fp32 SIMT GEMM (CUDA/OpenCL) – shared-memory tiled, register-blocked,
# coalesced vector loads, adaptive tile / split-K for occupancy-limited shapes.
# ---------------------------------------------------------------------------
_FP32_GEMM_CFG_WIDE = (128, 64, 8, 4, 1, 4, 4)   # 64 acc/thread, higher peak for saturated grids
_FP32_GEMM_CFG_SMALL = (64, 64, 8, 2, 2, 4, 4)   # 32 acc/thread, 2x blocks for occupancy
_FP32_GEMM_CFG_SMALL_N = (128, 32, 8, 4, 1, 4, 4)

def _fp32_fast_device(x:Tensor) -> bool:
  dev = x.device
  return isinstance(dev, str) and dev.split(":")[0] in ("CUDA", "CL")

# ---------------------------------------------------------------------------
# CPU fast path: dedicated NumPy + C/OpenMP AVX2 kernels (with optional OpenBLAS fallback).
# When the C kernel library cannot be built, the generic tinygrad CPU path is used.
# ---------------------------------------------------------------------------
def _cpu_fast_device(x:Tensor) -> bool:
  dev = x.device
  return isinstance(dev, str) and dev.split(":")[0] == "CPU" and _openblas_sgemm() is not None

def _cpu_numpy_path_device(x:Tensor) -> bool:
  """True when the dedicated NumPy/C CPU path can run (OpenBLAS or the C kernel lib)."""
  dev = x.device
  if not (isinstance(dev, str) and dev.split(":")[0] == "CPU"): return False
  try:
    from extra.models.rfdetr_cpu_kernels import load_kernels
    if load_kernels() is not None: return True
  except Exception:
    pass
  return _openblas_sgemm() is not None

_OPENBLAS_LIB = None

@functools.cache
def _openblas_sgemm():
  global _OPENBLAS_LIB
  candidates: list[str] = []
  for env in ("RFDETR_OPENBLAS", "OPENBLAS_PATH"):
    if (p := os.environ.get(env)): candidates.append(p)
  try:
    import scipy_openblas32  # type: ignore[import-not-found]
    candidates.append(os.path.join(scipy_openblas32.get_lib_dir(), scipy_openblas32.get_library(fullname=True)))
  except Exception: pass
  for libname in ("openblas", "openblas0"):
    if (p := ctypes.util.find_library(libname)): candidates.append(p)
  argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
              ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_int]
  for path in candidates:
    if not path: continue
    try:
      lib = ctypes.CDLL(path)
      for sym in ("scipy_cblas_sgemm", "cblas_sgemm"):
        fn = getattr(lib, sym, None)
        if fn is not None:
          fn.restype = None
          fn.argtypes = argtypes
          _OPENBLAS_LIB = lib
          # honor an explicit thread cap; otherwise OpenBLAS uses its environment/default
          if (nt := os.environ.get("RFDETR_CPU_THREADS")):
            for sym_t in ("scipy_openblas_set_num_threads", "openblas_set_num_threads"):
              setter = getattr(lib, sym_t, None)
              if setter is not None:
                setter.argtypes = [ctypes.c_int]
                setter(int(nt))
          return fn
    except OSError:
      continue
  return None

def _cpu_arr(t:Tensor) -> tuple[Tensor, np.ndarray]:
  """Return a contiguous realized CPU Tensor and a writable NumPy view of its buffer."""
  u = t.uop
  while u.op in (Ops.RESHAPE, Ops.BITCAST, Ops.DETACH): u = u.src[0]
  np_dtype = np.bool_ if t.dtype == dtypes.bool else np.float32
  if u.op is Ops.BUFFER:
    buf = u.buffer.ensure_allocated()
    return t, np.frombuffer(buf.as_memoryview(allow_zero_copy=True), dtype=np_dtype).reshape(t.shape)
  t2 = t if t.uop.contiguous_view() is not None else t.contiguous()
  t2 = t2.realize()
  mv = t2.uop.buffer.ensure_allocated().as_memoryview(allow_zero_copy=True)
  return t2, np.frombuffer(mv, dtype=np_dtype).reshape(t2.shape)

def _cpu_empty(shape:tuple[int, ...]) -> tuple[Tensor, np.ndarray]:
  t = Tensor(UOp.new_buffer("CPU", prod(shape), dtypes.float32).reshape(*shape))
  mv = t.uop.buffer.ensure_allocated().as_memoryview(allow_zero_copy=True)
  return t, np.frombuffer(mv, dtype=np.float32).reshape(shape)

def _cpu_from_numpy(a:np.ndarray) -> Tensor:
  t, view = _cpu_empty(tuple(a.shape))
  view[...] = np.asarray(a, dtype=np.float32).reshape(view.shape)
  return t

def _gelu_cpu_np(x:np.ndarray) -> np.ndarray:
  one, half = np.float32(1.0), np.float32(0.5)
  z = x * np.float32(1.0 / math.sqrt(2.0))
  s = np.where(z < np.float32(0.0), np.float32(-1.0), one).astype(np.float32)
  t = one / (one + np.float32(0.3275911) * s * z)
  poly = np.float32(1.061405429)
  for c in (-1.453152027, 1.421413741, -0.284496736, 0.254829592):
    poly = poly * t + np.float32(c)
  erf = s * (one - t * poly * np.exp(-(z * z)))
  return (x * half * (one + erf)).astype(np.float32, copy=False)

def _cblas_sgemm_into(fn, a2d:np.ndarray, b2d:np.ndarray, out2d:np.ndarray, trans_b:bool) -> None:
  M, K = a2d.shape
  N = b2d.shape[0] if trans_b else b2d.shape[1]
  assert out2d.shape == (M, N), (out2d.shape, M, N)
  assert b2d.shape == ((N, K) if trans_b else (K, N)), (b2d.shape, N, K, trans_b)
  fn(101, 111, 112 if trans_b else 111, M, N, K, 1.0, a2d.ctypes.data, K,
     b2d.ctypes.data, K if trans_b else N, 0.0, out2d.ctypes.data, N)


def _contig_f32(t:Tensor) -> Tensor:
  return t if t.uop.contiguous_view() is not None else t.contiguous()


def _fp32_gemm_sched_cost(cfg:tuple, batch:int, M:int, N:int, K:int, S:int) -> float:
  BM, BN, BK = cfg[:3]
  cap = 4 if BM == 128 else 6  # resident blocks per SM (register-limited)
  eff = 1.0 if BM == 128 else 0.90
  KT = (K + BK - 1) // BK
  tiles = (KT + S - 1) // S if S > 1 else KT
  blocks = batch * ((M + BM - 1) // BM) * ((N + BN - 1) // BN) * S
  block_work = BM * BN * min(tiles * BK, K) * 2
  rem, total = blocks, 0.0
  while rem > 0:
    wb = min(rem, 30 * cap)
    rem -= wb
    m = (wb + 29) // 30
    g = 0.60 if m <= 1 else 0.85 if m == 2 else 0.93 if m == 3 else 1.0
    total += m * block_work / (eff * g)
  t = total / 1.5e11
  if S > 1:
    t += (2 * S * batch * M * N * 4) / 2.5e11 + 4e-6  # partial write/read + reduce launch
  return t

@functools.cache
def _fp32_gemm_plan(M:int, N:int, K:int, batch:int, trans_b:bool):
  if N <= 48:
    return _FP32_GEMM_CFG_SMALL_N, 1
  # shape-specialized cases measured faster than the generic cost model
  if batch > 1 and N <= 64 and M >= 1000 and K >= 1000 and K % 8 != 0:
    return _FP32_GEMM_CFG_WIDE, 2
  KT = max(1, (K + 7) // 8)
  best = None
  for cfg in (_FP32_GEMM_CFG_WIDE, _FP32_GEMM_CFG_SMALL):
    for S in range(1, min(64, KT) + 1):
      c = _fp32_gemm_sched_cost(cfg, batch, M, N, K, S)
      if best is None or c < best[0]:
        best = (c, cfg, S)
  cfg, S = best[1], best[2]
  if (not trans_b and batch == 1 and N == 384 and K >= 1024 and M >= 1000 and cfg == _FP32_GEMM_CFG_WIDE and S == 2):
    cfg = _FP32_GEMM_CFG_SMALL
  if (not trans_b and batch == 1 and N == 1152 and K == 384 and 650 <= M <= 700 and cfg == _FP32_GEMM_CFG_WIDE):
    cfg = _FP32_GEMM_CFG_SMALL
  return cfg, S

def _gelu_exact_uop(x:UOp) -> UOp:
  f = lambda v: UOp.const(float(v), dtypes.float32)
  zero, one, neg_one = f(0.0), f(1.0), f(-1.0)
  z = x * f(1.0 / math.sqrt(2.0))
  s = (z < zero).where(neg_one, one)
  t = (one + f(0.3275911) * s * z).reciprocal()
  poly = f(1.061405429)
  for c in (-1.453152027, 1.421413741, -0.284496736, 0.254829592): poly = poly * t + f(c)
  erf = s * (one - t * poly * ((z * z) * neg_one).exp())
  return x * f(0.5) * (one + erf)


@functools.cache
def _fp32_gemm_kernel(batch:int, M:int, N:int, K:int, cfg:tuple, trans_b:bool, split_k:int=1, has_bias:bool=False, act:str|None=None, out_mode:str|None=None, out_spec:tuple=(), has_res:bool=False):
  BM, BN, BK, WM, WN, UM, UN = cfg
  LANES_M, LANES_N = 4, 8
  THREADS = WM * WN * 32
  TM, TN = BM // (WM * LANES_M), BN // (WN * LANES_N)
  assert TM % UM == 0 and TN % UN == 0
  EPT_A, EPT_B = BM * BK // THREADS, BN * BK // THREADS
  assert EPT_A * THREADS == BM * BK and EPT_B * THREADS == BN * BK
  S = split_k
  KT = (K + BK - 1) // BK
  TILES_PER = (KT + S - 1) // S if S > 1 else KT
  use_vec_a = EPT_A % 4 == 0 and K % BK == 0
  use_vec_b_nn = (not trans_b) and EPT_B % 4 == 0 and (N % 4 == 0)
  use_vec_b_tb = trans_b and EPT_B % 4 == 0 and (K % BK == 0)
  pad_a, pad_b = 4, 4
  kname = f"fp32_gemm_{'tb' if trans_b else 'nn'}_{batch}_{M}_{N}_{K}_{BM}x{BN}x{BK}" + (f"_sk{S}" if S > 1 else "") + ("_b" if has_bias else "") + (f"_{act}" if act else "") + ("_r" if has_res else "")

  def kernel(c:UOp, a:UOp, b:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    bm_id = UOp.range((M + BM - 1) // BM, 0, AxisType.GLOBAL)
    bn_id = UOp.range((N + BN - 1) // BN, 1, AxisType.GLOBAL)
    if S > 1:
      bs_id = UOp.range(batch * S, 2, AxisType.GLOBAL)
      bb_id = bs_id // S if batch > 1 else None
      ks = bs_id % S
    else:
      bs_id = None
      bb_id = UOp.range(batch, 2, AxisType.GLOBAL) if batch > 1 else None
      ks = None
    wave_m = UOp.range(WM, 3, AxisType.LOCAL)
    wave_n = UOp.range(WN, 4, AxisType.LOCAL)
    lane = UOp.range(32, -1, AxisType.WARP)
    tid = (wave_m * WN + wave_n) * 32 + lane
    A_local = UOp.placeholder((BK, BM + pad_a), a.dtype, slot=0, addrspace=AddrSpace.LOCAL).shrink_to((BK, BM))
    B_local = UOp.placeholder((BK, BN + pad_b), b.dtype, slot=1, addrspace=AddrSpace.LOCAL).shrink_to((BK, BN))
    k_tile = UOp.range(TILES_PER, 100)
    kt_global = (ks * TILES_PER + k_tile) if S > 1 else k_tile
    in_k = (kt_global < KT) if S > 1 else None
    af = a.reshape(batch * M * K)
    bf = b.reshape(batch * (N * K if trans_b else K * N))
    a_off = 0 if bb_id is None else bb_id * (M * K)
    b_off = 0 if bb_id is None else bb_id * (N * K if trans_b else K * N)
    a_stores, b_stores = [], []
    if use_vec_a:
      nch = EPT_A // 4
      cpr = BK // 4
      for ch in range(nch):
        l = ch * THREADS + tid
        mi = l // cpr
        kc = l % cpr
        mg = bm_id * BM + mi
        valid = (mg < M) & in_k if S > 1 else (mg < M)
        for u in range(4):
          ki = kc * 4 + u
          kg = kt_global * BK + ki
          a_stores.append(A_local[ki, mi].store(af.index((a_off + mg * K + kg).valid(valid)).load()))
    else:
      for s in range(EPT_A):
        l = s * THREADS + tid
        ki, mi = l // BM, l % BM
        mg, kg = bm_id * BM + mi, kt_global * BK + ki
        valid = (mg < M) & (kg < K)
        a_stores.append(A_local[ki, mi].store(af.index((a_off + mg * K + kg).valid(valid)).load()))
    if use_vec_b_nn:
      nch = EPT_B // 4
      cpr = BN // 4
      for ch in range(nch):
        l = ch * THREADS + tid
        ki = l // cpr
        nc = l % cpr
        ng = bn_id * BN + nc * 4
        kg = kt_global * BK + ki
        valid = (kg < K) & (ng + 4 <= N)
        for u in range(4):
          b_stores.append(B_local[ki, nc * 4 + u].store(bf.index((b_off + kg * N + ng + u).valid(valid)).load()))
    elif use_vec_b_tb:
      nch = EPT_B // 4
      cpr = BK // 4
      for ch in range(nch):
        l = ch * THREADS + tid
        ni = l // cpr
        kc = l % cpr
        ng = bn_id * BN + ni
        valid = (ng < N) & in_k if S > 1 else (ng < N)
        for u in range(4):
          ki = kc * 4 + u
          kg = kt_global * BK + ki
          b_stores.append(B_local[ki, ni].store(bf.index((b_off + ng * K + kg).valid(valid)).load()))
    else:
      for s in range(EPT_B):
        l = s * THREADS + tid
        ki, ni = l // BN, l % BN
        kg, ng = kt_global * BK + ki, bn_id * BN + ni
        valid = (kg < K) & (ng < N)
        b_idx = (kg * N + ng) if not trans_b else (ng * K + kg)
        b_stores.append(B_local[ki, ni].store(bf.index((b_idx + b_off).valid(valid)).load()))
    A_store, B_store = UOp.group(*a_stores), UOp.group(*b_stores)
    barrier = UOp.barrier(A_store, B_store)
    A_local, B_local = A_local.after(barrier), B_local.after(barrier)
    lane_m, lane_n = lane // LANES_N, lane % LANES_N
    acc = UOp.placeholder((TM, TN), dtypes.float, slot=2, addrspace=AddrSpace.REG)
    acc = acc.after(acc.store(acc.zeros_like(buffer=False)))
    k = UOp.range(BK, 101)
    av = A_local[k].reshape(WM, TM // UM, LANES_M, UM)[wave_m, :, lane_m, :].reshape(TM, 1).expand(TM, TN)
    bv = B_local[k].reshape(WN, TN // UN, LANES_N, UN)[wave_n, :, lane_n, :].reshape(1, TN).expand(TM, TN)
    acc_store = acc.store(acc.after(k) + (av * bv))
    acc_final = acc.after(acc_store.end(k).barrier().end(k_tile))
    if S > 1:
      cflat = c.reshape(batch * S * M * N)
      c_off = bs_id * (M * N)
    else:
      cflat = c.reshape(batch * M * N)
      c_off = 0 if bb_id is None else bb_id * (M * N)
    bflat = bias.reshape(N) if has_bias else None
    rflat = res.reshape(batch * M * N) if has_res else None
    def _out_idx(mg, ng0):
      if out_mode is None:
        return mg * N + ng0 + c_off
      if out_mode == "qkv":
        B, H, Ntok, D, C = out_spec
        bt, nt = mg // Ntok, mg % Ntok
        part = ng0 // C
        c = ng0 % C
        h, d = c // D, c % D
        return part * (B * H * Ntok * D) + (bt * H + h) * (Ntok * D) + nt * D + d
      if out_mode == "attn_out":
        B, H, Ntok, D = out_spec
        C = H * D
        b, h = bb_id // H, bb_id % H
        return b * (Ntok * C) + mg * C + h * D + ng0
      raise ValueError(out_mode)
    col_ng, col_bias, col_base = [], [], []
    for t in range(TN):
      it_n, un = t // UN, t % UN
      ni0 = wave_n * (TN // UN * LANES_N * UN) + it_n * (LANES_N * UN) + lane_n * UN
      ng0 = bn_id * BN + ni0
      ng = ng0 + un
      col_ng.append(ng)
      col_base.append((ng0, un))
      if has_bias: col_bias.append(bflat.index(ng.valid(ng < N)).load())
    stores = []
    for s in range(TM):
      it_m, um = s // UM, s % UM
      mi = wave_m * (TM // UM * LANES_M * UM) + it_m * (LANES_M * UM) + lane_m * UM + um
      mg = bm_id * BM + mi
      for t in range(TN):
        ng0, un = col_base[t]
        ng = col_ng[t]
        val = acc_final[s, t]
        if has_bias: val = val + col_bias[t]
        if act == "gelu": val = _gelu_exact_uop(val)
        elif act == "relu": val = val.maximum(UOp.const(0.0, dtypes.float32))
        valid = (mg < M) & (ng < N)
        if has_res:
          val = val + rflat.index((mg * N + ng + c_off).valid(valid)).load()
        stores.append(cflat.index((_out_idx(mg, ng0) + un).valid(valid)).store(val))
    sink = UOp.group(*stores)
    sink = sink.end(wave_m, wave_n, lane)
    if S > 1:
      sink = sink.end(bs_id, bn_id, bm_id)
    elif bb_id is not None:
      sink = sink.end(bb_id, bn_id, bm_id)
    else:
      sink = sink.end(bn_id, bm_id)
    return sink.sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel

@functools.cache
def _fp32_reduce_kernel(batch:int, M:int, N:int, S:int, threads:int=128, has_bias:bool=False, act:str|None=None, out_mode:str|None=None, out_spec:tuple=(), has_res:bool=False):
  MN, NEL = M * N, batch * M * N
  kname = f"fp32_reduce_{batch}_{M}_{N}_{S}" + ("_b" if has_bias else "") + (f"_{act}" if act else "") + (f"_{out_mode}" if out_mode else "") + ("_r" if has_res else "")
  def kernel(out:UOp, part:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    blk = UOp.range((NEL + threads - 1) // threads, 0, AxisType.GLOBAL)
    tid = UOp.range(threads, 1, AxisType.LOCAL)
    idx = blk * threads + tid
    valid = idx < NEL
    of, pf = out.reshape(batch * M * N if out_mode is None else NEL), part.reshape(batch * S * MN)
    b, rem = idx // MN, idx % MN
    acc = UOp.const(0.0, dtypes.float32)
    for s in range(S):
      acc = acc + pf.index(((b * S + s) * MN + rem).valid(valid)).load()
    if has_bias:
      bf = bias.reshape(N)
      acc = acc + bf.index((rem % N).valid(valid)).load()
    if act == "gelu": acc = _gelu_exact_uop(acc)
    elif act == "relu": acc = acc.maximum(UOp.const(0.0, dtypes.float32))
    if has_res:
      rf = res.reshape(batch * M * N) if out_mode is None else res.reshape(NEL)
      acc = acc + rf.index(idx.valid(valid)).load()
    if out_mode is None:
      dst = idx
    elif out_mode == "qkv":
      B, H, Ntok, D, C = out_spec
      row, col = rem // N, rem % N
      bt, nt = row // Ntok, row % Ntok
      part, c = col // C, col % C
      h, d = c // D, c % D
      dst = part * (B * H * Ntok * D) + (bt * H + h) * (Ntok * D) + nt * D + d
    elif out_mode == "attn_out":
      B, H, Ntok, D = out_spec
      C = H * D
      row, col = rem // N, rem % N
      dst = (b // H) * (M * C) + row * C + (b % H) * D + col
    else:
      raise ValueError(out_mode)
    return of.index(dst.valid(valid)).store(acc).end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel

def _cpu_apply_epilogue(out_np:np.ndarray, bias:Tensor|None, act:str|None, residual:Tensor|None) -> None:
  if bias is not None:
    _, bn = _cpu_arr(bias.reshape(bias.shape[0]))
    out_np += bn
  if act == "gelu": out_np[...] = _gelu_cpu_np(out_np)
  elif act == "relu": np.maximum(out_np, np.float32(0.0), out=out_np)
  if residual is not None:
    _, rn = _cpu_arr(residual.reshape(out_np.shape))
    out_np += rn

def _matmul_cpu(a:Tensor, b:Tensor, trans_b:bool=False, bias:Tensor|None=None, act:str|None=None,
                out_mode:str|None=None, out_spec:tuple=(), out_shape:tuple|None=None, residual:Tensor|None=None) -> Tensor|None:
  fn = _openblas_sgemm()
  if fn is None or a.dtype != dtypes.float32 or b.dtype != dtypes.float32: return None
  if bias is not None and bias.ndim != 1: return None
  if out_mode not in (None, "attn_out"): return None
  if b.ndim == 2:
    if out_mode == "attn_out": return None
    K, N = (b.shape[1], b.shape[0]) if trans_b else (b.shape[0], b.shape[1])
    if a.shape[-1] != K: return None
    lead = a.shape[:-1]
    M = prod(lead) if lead else 1
    result_shape = (out_shape if out_shape is not None else (*(lead if lead else (1,)), N))
    if bias is not None and bias.shape[0] != N: return None
    if residual is not None and residual.numel() != prod(result_shape): return None
    pt, pn = _cpu_arr(a.reshape(M, K))
    bt, bn = _cpu_arr(b.reshape(*b.shape))
    ot, on = _cpu_empty(result_shape)
    _cblas_sgemm_into(fn, pn, bn, on.reshape(M, N), trans_b)
    _cpu_apply_epilogue(on, bias, act, residual)
    return ot if out_shape is not None else ot.reshape(*lead, N)
  if b.ndim != 3 or a.ndim < 3 or a.shape[:-2] != b.shape[:-2]: return None
  lead = a.shape[:-2]
  batch = prod(lead) if lead else 1
  M, K = a.shape[-2], a.shape[-1]
  N = b.shape[-2] if trans_b else b.shape[-1]
  if trans_b and b.shape[-1] != K: return None
  if not trans_b and b.shape[-2] != K: return None
  result_shape = (out_shape if out_shape is not None else (*lead, M, N))
  if bias is not None and bias.shape[0] != N: return None
  if residual is not None and residual.numel() != prod(result_shape): return None
  pt, pn = _cpu_arr(a.reshape(batch, M, K))
  bt, bn = _cpu_arr(b.reshape(batch, *(b.shape[-2:])))
  tmp_t, tmp_n = _cpu_empty((batch, M, N))
  for i in range(batch):
    _cblas_sgemm_into(fn, pn[i], bn[i], tmp_n[i], trans_b)
  if out_mode == "attn_out":
    B, H, Ntok, D = out_spec
    assert batch == B * H and M == Ntok and N == D and result_shape == (B, Ntok, H * D), (out_spec, result_shape, batch, M, N)
    ot, on = _cpu_empty(result_shape)
    on[...] = tmp_n.reshape(B, H, Ntok, D).transpose(0, 2, 1, 3).reshape(result_shape)
    _cpu_apply_epilogue(on, bias, act, residual)
    return ot
  ot, on = _cpu_empty(result_shape)
  on[...] = tmp_n.reshape(result_shape)
  _cpu_apply_epilogue(on, bias, act, residual)
  return ot

def _matmul_f32(a:Tensor, b:Tensor, trans_b:bool=False, bias:Tensor|None=None, act:str|None=None,
                out_mode:str|None=None, out_spec:tuple=(), out_shape:tuple|None=None, residual:Tensor|None=None) -> Tensor:
  fallback = a.matmul(b.transpose(-2, -1)) if trans_b else a.matmul(b)
  if bias is not None: fallback = fallback + bias
  if act == "gelu": fallback = fallback.gelu(approximate="none")
  elif act == "relu": fallback = fallback.relu()
  if residual is not None: fallback = fallback + residual
  if _cpu_fast_device(a) and a.dtype == dtypes.float32 and b.dtype == dtypes.float32:
    r = _matmul_cpu(a, b, trans_b, bias, act, out_mode, out_spec, out_shape, residual)
    if r is not None: return r
    return fallback
  if not _fp32_fast_device(a) or a.dtype != dtypes.float32 or b.dtype != dtypes.float32:
    return fallback
  if bias is not None and (bias.ndim != 1):
    return fallback
  if bias is not None:
    N_check = b.shape[0] if trans_b else (b.shape[-1] if b.ndim > 1 else b.shape[1])
    if bias.shape[0] != N_check: return fallback
  if b.ndim == 2:
    K, N = (b.shape[1], b.shape[0]) if trans_b else (b.shape[0], b.shape[1])
    if a.shape[-1] != K: return fallback
    lead = a.shape[:-1]
    M = prod(lead)
    batch = 1
    cfg, S = _fp32_gemm_plan(M, N, K, batch, trans_b)
    a3 = _contig_f32(a.reshape(1, M, K))
    b3 = _contig_f32(b.reshape(1, *b.shape))
    bf = _contig_f32(bias) if bias is not None else None
    if residual is not None:
      if residual.numel() != M * N: return fallback
      if bf is None: return fallback
      rf = _contig_f32(residual.reshape(M * N))
    else: rf = None
    if S > 1:
      c3 = Tensor.empty(1, S, M, N, dtype=dtypes.float32, device=a.device)
      p = Tensor.custom_kernel(c3, a3, b3, fxn=_fp32_gemm_kernel(1, M, N, K, cfg, trans_b, S))[0]
      out = Tensor.empty(*(out_shape if out_shape is not None else (1, M, N)), dtype=dtypes.float32, device=a.device)
      rk = _fp32_reduce_kernel(1, M, N, S, 128, bias is not None, act, out_mode, out_spec, rf is not None)
      y = Tensor.custom_kernel(out, p, *(() if bf is None else (bf,)), *(() if rf is None else (rf,)), fxn=rk)[0]
      return y if out_shape is not None else y.reshape(*lead, N)
    c3 = Tensor.empty(*(out_shape if out_shape is not None else (1, M, N)), dtype=dtypes.float32, device=a.device)
    gk = _fp32_gemm_kernel(1, M, N, K, cfg, trans_b, 1, bias is not None, act, out_mode if S == 1 else None, out_spec, rf is not None)
    out = Tensor.custom_kernel(c3, a3, b3, *(() if bf is None else (bf,)), *(() if rf is None else (rf,)), fxn=gk)[0]
    return out if out_shape is not None else out.reshape(*lead, N)
  if a.ndim != b.ndim or a.shape[:-2] != b.shape[:-2]: return fallback
  lead = a.shape[:-2]
  batch = prod(lead) if lead else 1
  M, K = a.shape[-2], a.shape[-1]
  N = b.shape[-2] if trans_b else b.shape[-1]
  if trans_b and b.shape[-1] != K: return fallback
  if not trans_b and b.shape[-2] != K: return fallback
  cfg, S = _fp32_gemm_plan(M, N, K, batch, trans_b)
  a3 = _contig_f32(a.reshape(batch, M, K))
  b3 = _contig_f32(b.reshape(batch, *b.shape[-2:]))
  bf = _contig_f32(bias) if bias is not None else None
  if residual is not None:
    if residual.numel() != batch * M * N: return fallback
    if bf is None: return fallback
    rf = _contig_f32(residual.reshape(batch * M * N))
  else: rf = None
  if S > 1:
    c3 = Tensor.empty(batch, S, M, N, dtype=dtypes.float32, device=a.device)
    p = Tensor.custom_kernel(c3, a3, b3, fxn=_fp32_gemm_kernel(batch, M, N, K, cfg, trans_b, S))[0]
    out = Tensor.empty(*(out_shape if out_shape is not None else (batch, M, N)), dtype=dtypes.float32, device=a.device)
    rk = _fp32_reduce_kernel(batch, M, N, S, 128, bias is not None, act, out_mode, out_spec, rf is not None)
    y = Tensor.custom_kernel(out, p, *(() if bf is None else (bf,)), *(() if rf is None else (rf,)), fxn=rk)[0]
    return y if out_shape is not None else y.reshape(*lead, M, N)
  c3 = Tensor.empty(*(out_shape if out_shape is not None else (batch, M, N)), dtype=dtypes.float32, device=a.device)
  gk = _fp32_gemm_kernel(batch, M, N, K, cfg, trans_b, 1, bias is not None, act, out_mode if S == 1 else None, out_spec, rf is not None)
  out = Tensor.custom_kernel(c3, a3, b3, *(() if bf is None else (bf,)), *(() if rf is None else (rf,)), fxn=gk)[0]
  return out if out_shape is not None else out.reshape(*lead, M, N)

@functools.cache
def _fp32_qkv_kernel(B:int, Ntok:int, H:int, D:int, K:int, cfg:tuple):
  C, M, N = H * D, B * Ntok, 3 * H * D
  BM, BN, BK, WM, WN, UM, UN = cfg
  LANES_M, LANES_N = 4, 8
  THREADS = WM * WN * 32
  TM, TN = BM // (WM * LANES_M), BN // (WN * LANES_N)
  EPT_A, EPT_B = BM * BK // THREADS, BN * BK // THREADS
  assert TM % UM == 0 and TN % UN == 0 and EPT_A * THREADS == BM * BK and EPT_B * THREADS == BN * BK
  KT = (K + BK - 1) // BK
  use_vec_a = EPT_A % 4 == 0 and K % BK == 0
  use_vec_b = EPT_B % 4 == 0 and N % 4 == 0
  pad = 4
  kname = f"fp32_qkv_{B}_{Ntok}_{H}_{D}_{BM}x{BN}x{BK}"

  def kernel(q:UOp, k:UOp, v:UOp, a:UOp, b:UOp, bias:UOp) -> UOp:
    bm_id = UOp.range((M + BM - 1) // BM, 0, AxisType.GLOBAL)
    bn_id = UOp.range((N + BN - 1) // BN, 1, AxisType.GLOBAL)
    wave_m = UOp.range(WM, 3, AxisType.LOCAL)
    wave_n = UOp.range(WN, 4, AxisType.LOCAL)
    lane = UOp.range(32, -1, AxisType.WARP)
    tid = (wave_m * WN + wave_n) * 32 + lane
    A_local = UOp.placeholder((BK, BM + pad), a.dtype, slot=0, addrspace=AddrSpace.LOCAL).shrink_to((BK, BM))
    B_local = UOp.placeholder((BK, BN + pad), b.dtype, slot=1, addrspace=AddrSpace.LOCAL).shrink_to((BK, BN))
    k_tile = UOp.range(KT, 100)
    af, bf = a.reshape(M * K), b.reshape(K * N)
    a_stores, b_stores = [], []
    if use_vec_a:
      cpr = BK // 4
      for ch in range(EPT_A // 4):
        l = ch * THREADS + tid
        mi, kc = l // cpr, l % cpr
        mg = bm_id * BM + mi
        valid = mg < M
        for u in range(4):
          ki = kc * 4 + u
          a_stores.append(A_local[ki, mi].store(af.index((mg * K + k_tile * BK + ki).valid(valid)).load()))
    else:
      for s_ in range(EPT_A):
        l = s_ * THREADS + tid
        ki, mi = l // BM, l % BM
        mg, kg = bm_id * BM + mi, k_tile * BK + ki
        valid = (mg < M) & (kg < K)
        a_stores.append(A_local[ki, mi].store(af.index((mg * K + kg).valid(valid)).load()))
    if use_vec_b:
      cpr = BN // 4
      for ch in range(EPT_B // 4):
        l = ch * THREADS + tid
        ki, nc = l // cpr, l % cpr
        kg, ng = k_tile * BK + ki, bn_id * BN + nc * 4
        valid = (kg < K) & (ng + 4 <= N)
        for u in range(4):
          b_stores.append(B_local[ki, nc * 4 + u].store(bf.index((kg * N + ng + u).valid(valid)).load()))
    else:
      for s_ in range(EPT_B):
        l = s_ * THREADS + tid
        ki, ni = l // BN, l % BN
        kg, ng = k_tile * BK + ki, bn_id * BN + ni
        valid = (kg < K) & (ng < N)
        b_stores.append(B_local[ki, ni].store(bf.index((kg * N + ng).valid(valid)).load()))
    A_store, B_store = UOp.group(*a_stores), UOp.group(*b_stores)
    barrier = UOp.barrier(A_store, B_store)
    A_local, B_local = A_local.after(barrier), B_local.after(barrier)
    lane_m, lane_n = lane // LANES_N, lane % LANES_N
    acc = UOp.placeholder((TM, TN), dtypes.float, slot=2, addrspace=AddrSpace.REG)
    acc = acc.after(acc.store(acc.zeros_like(buffer=False)))
    kk = UOp.range(BK, 101)
    av = A_local[kk].reshape(WM, TM // UM, LANES_M, UM)[wave_m, :, lane_m, :].reshape(TM, 1).expand(TM, TN)
    bv = B_local[kk].reshape(WN, TN // UN, LANES_N, UN)[wave_n, :, lane_n, :].reshape(1, TN).expand(TM, TN)
    acc_store = acc.store(acc.after(kk) + (av * bv))
    acc_final = acc.after(acc_store.end(kk).barrier().end(k_tile))
    qf, kf, vf = q.reshape(B * H * Ntok * D), k.reshape(B * H * Ntok * D), v.reshape(B * H * Ntok * D)
    bflat = bias.reshape(N)
    col_ng, col_bias, col_base = [], [], []
    for t in range(TN):
      it_n, un = t // UN, t % UN
      ni0 = wave_n * (TN // UN * LANES_N * UN) + it_n * (LANES_N * UN) + lane_n * UN
      ng0 = bn_id * BN + ni0
      ng = ng0 + un
      col_ng.append(ng); col_base.append((ng0, un))
      col_bias.append(bflat.index(ng.valid(ng < N)).load())
    zc, onec, twoc = UOp.const(0, dtypes.int32), UOp.const(1, dtypes.int32), UOp.const(2, dtypes.int32)
    stores = []
    for s_ in range(TM):
      it_m, um = s_ // UM, s_ % UM
      mi = wave_m * (TM // UM * LANES_M * UM) + it_m * (LANES_M * UM) + lane_m * UM + um
      mg = bm_id * BM + mi
      bt, nt = mg // Ntok, mg % Ntok
      for t in range(TN):
        ng0, un = col_base[t]
        ng = col_ng[t]
        val = acc_final[s_, t] + col_bias[t]
        valid = (mg < M) & (ng < N)
        part, rem = ng0 // C, ng0 % C
        hh, dd = rem // D, rem % D
        dst = (bt * H + hh) * (Ntok * D) + nt * D + dd + un
        stores.append(qf.index(dst.valid(valid & part.eq(zc))).store(val))
        stores.append(kf.index(dst.valid(valid & part.eq(onec))).store(val))
        stores.append(vf.index(dst.valid(valid & part.eq(twoc))).store(val))
    sink = UOp.group(*stores).end(wave_m, wave_n, lane).end(bn_id, bm_id)
    return sink.sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel

def _qkv_linear_f32(x:Tensor, weight:Tensor, bias:Tensor, H:int) -> Tensor:
  B, N, C = x.shape
  D = C // H
  if _cpu_fast_device(x) and x.dtype == dtypes.float32:
    if weight.dtype == dtypes.float32 and (fn := _openblas_sgemm()) is not None:
      xt, xn = _cpu_arr(x.reshape(B * N, C))
      wt, wn = _cpu_arr(weight)
      bt, bn = _cpu_arr(bias)
      qt, qn = _cpu_empty((B * N, 3 * C))
      _cblas_sgemm_into(fn, xn, wn, qn, False)
      qn += bn
      qkv = qn.reshape(B, N, 3, H, D)
      return tuple(_cpu_from_numpy(np.ascontiguousarray(qkv[:, :, part].transpose(0, 2, 1, 3))) for part in range(3))
    qkv = x.linear(weight, bias).reshape(B, N, 3, H, D)
    return qkv[:, :, 0].permute(0, 2, 1, 3), qkv[:, :, 1].permute(0, 2, 1, 3), qkv[:, :, 2].permute(0, 2, 1, 3)
  x2 = _contig_f32(x.reshape(B * N, C))
  w2 = _contig_f32(weight)
  b2 = _contig_f32(bias)
  cfg, S = _fp32_gemm_plan(B * N, 3 * C, C, 1, False)
  if S == 1 and _fp32_fast_device(x) and x.dtype == dtypes.float32 and D % 4 == 0 and C % 4 == 0:
    q = Tensor.empty(B, H, N, D, dtype=dtypes.float32, device=x.device)
    k = Tensor.empty(B, H, N, D, dtype=dtypes.float32, device=x.device)
    v = Tensor.empty(B, H, N, D, dtype=dtypes.float32, device=x.device)
    outs = Tensor.custom_kernel(q, k, v, x2, w2, b2, fxn=_fp32_qkv_kernel(B, N, H, D, C, cfg))
    return outs[0], outs[1], outs[2]
  qkv = _matmul_f32(x2, w2, False, b2, None, "qkv", (B, H, N, D, C), (3, B, H, N, D))
  qkv.realize()
  return qkv[0], qkv[1], qkv[2]

def _linear_f32(x:Tensor, weight:Tensor, bias:Tensor|None=None, act:str|None=None, residual:Tensor|None=None) -> Tensor:
  if not (_fp32_fast_device(x) or _cpu_fast_device(x)) or x.dtype != dtypes.float32 or x.ndim < 2:
    y = x.linear(weight, bias)
    if act == "gelu": y = y.gelu(approximate="none")
    elif act == "relu": y = y.relu()
    return y + residual if residual is not None else y
  return _matmul_f32(x, weight, False, bias, act, residual=residual)

def _linear_gelu_f32(x:Tensor, lin, residual:Tensor|None=None) -> Tensor:
  if getattr(lin, "_optimized", False) and getattr(lin, "_half", False) and getattr(lin, "_wmma", False):
    return _RK.wmma_linear(x, lin._w_nk, lin.bias, act="gelu", residual=residual)
  if getattr(lin, "_optimized", False) and not getattr(lin, "_half", False) and (_fp32_fast_device(x) or _cpu_fast_device(x)):
    return _linear_f32(x, lin.weight, lin.bias, "gelu", residual)
  y = lin(x).gelu(approximate="none")
  return y + residual if residual is not None else y

def _linear_relu(x:Tensor, lin, residual:Tensor|None=None) -> Tensor:
  if getattr(lin, "_optimized", False) and getattr(lin, "_half", False) and getattr(lin, "_wmma", False):
    return _RK.wmma_linear(x, lin._w_nk, lin.bias, act="relu", residual=residual)
  if getattr(lin, "_optimized", False) and not getattr(lin, "_half", False) and (_fp32_fast_device(x) or _cpu_fast_device(x)):
    return _linear_f32(x, lin.weight, lin.bias, "relu", residual)
  y = lin(x).relu()
  return y + residual if residual is not None else y

@functools.cache
def _fp32_softmax_kernel(rows:int, N:int, scale:float):
  threads = 32
  steps = (N + threads - 1) // threads
  def kernel(out:UOp, x:UOp) -> UOp:
    row = UOp.range(rows, 0, AxisType.GLOBAL)
    tid = UOp.range(threads, 1, AxisType.LOCAL)
    smem_max = UOp.placeholder((threads,), dtypes.float32, slot=0, addrspace=AddrSpace.LOCAL)
    smem_sum = UOp.placeholder((threads,), dtypes.float32, slot=1, addrspace=AddrSpace.LOCAL)
    xf = x.reshape(rows * N)
    neg_inf = UOp.const(-math.inf, dtypes.float32)
    scale_c = UOp.const(scale, dtypes.float32)
    vals = []
    local_max = neg_inf
    for s in range(steps):
      idx = tid + s * threads
      valid = idx < N
      v = xf.index((row * N + idx).valid(valid)).load() * scale_c
      vals.append((v, valid))
      local_max = local_max.maximum(valid.where(v, neg_inf))
    st_max = smem_max[tid].store(local_max)
    sm_max = smem_max.after(st_max.barrier())
    block_max = sm_max[0].load()
    for j in range(1, threads): block_max = block_max.maximum(sm_max[j].load())
    local_sum = UOp.const(0.0, dtypes.float32)
    exps = []
    for s, (v, valid) in enumerate(vals):
      e = (v - block_max).exp()
      e = valid.where(e, UOp.const(0.0, dtypes.float32))
      exps.append((e, valid, s))
      local_sum = local_sum + e
    st_sum = smem_sum[tid].store(local_sum)
    sm_sum = smem_sum.after(st_sum.barrier())
    block_sum = sm_sum[0].load()
    for j in range(1, threads): block_sum = block_sum + sm_sum[j].load()
    inv = block_sum.reciprocal()
    outf = out.reshape(rows * N)
    stores = []
    for e, valid, s in exps:
      idx = tid + s * threads
      stores.append(outf.index((row * N + idx).valid(valid)).store(e * inv))
    sink = UOp.group(*stores)
    return sink.end(tid).end(row).sink(arg=KernelInfo(name=f"fp32_softmax_{rows}_{N}", opts_to_apply=())).simplify()
  return kernel

def _softmax_f32(x:Tensor, axis:int=-1, scale:float=1.0) -> Tensor:
  if axis != -1: return (x * scale).softmax(axis=axis)
  if _cpu_fast_device(x) and x.dtype == dtypes.float32:
    N = x.shape[-1]
    lead = x.shape[:-1]
    rows = prod(lead) if lead else 1
    xt, xn = _cpu_arr(x.reshape(rows, N))
    ot, on = _cpu_empty((rows, N))
    z = xn * np.float32(scale)
    z = z - z.max(axis=-1, keepdims=True)
    np.exp(z, out=z)
    z = z / z.sum(axis=-1, keepdims=True)
    on[...] = z
    return ot.reshape(*lead, N)
  if x.dtype != dtypes.float32 or not _fp32_fast_device(x) or x.shape[-1] < 64:
    return (x * scale).softmax(axis=axis)
  N = x.shape[-1]
  lead = x.shape[:-1]
  rows = prod(lead) if lead else 1
  x2 = _contig_f32(x.reshape(rows, N))
  out = Tensor.empty(rows, N, dtype=dtypes.float32, device=x.device)
  y = Tensor.custom_kernel(out, x2, fxn=_fp32_softmax_kernel(rows, N, float(scale)))[0]
  return y.reshape(*lead, N)

@functools.cache
def _fp32_layernorm_kernel(rows:int, N:int, eps:float, act:str|None=None):
  threads = 32 if N <= 512 else 64 if N <= 1024 else 128
  steps = (N + threads - 1) // threads
  kname = f"fp32_layernorm_{rows}_{N}" + (f"_{act}" if act else "")
  def kernel(out:UOp, x:UOp, w:UOp, b:UOp) -> UOp:
    row = UOp.range(rows, 0, AxisType.GLOBAL)
    tid = UOp.range(threads, 1, AxisType.LOCAL)
    smem_sum = UOp.placeholder((threads,), dtypes.float32, slot=0, addrspace=AddrSpace.LOCAL)
    smem_var = UOp.placeholder((threads,), dtypes.float32, slot=1, addrspace=AddrSpace.LOCAL)
    xf = x.reshape(rows * N)
    wf, bf = w.reshape(N), b.reshape(N)
    vals, local_sum = [], UOp.const(0.0, dtypes.float32)
    for s in range(steps):
      idx = tid + s * threads
      valid = idx < N
      v = xf.index((row * N + idx).valid(valid)).load()
      vals.append((v, valid))
      local_sum = local_sum + valid.where(v, UOp.const(0.0, dtypes.float32))
    st_sum = smem_sum[tid].store(local_sum)
    sm_sum = smem_sum.after(st_sum.barrier())
    total = sm_sum[0].load()
    for j in range(1, threads): total = total + sm_sum[j].load()
    mean = total * UOp.const(1.0 / N, dtypes.float32)
    local_var = UOp.const(0.0, dtypes.float32)
    for v, valid in vals:
      d = valid.where(v - mean, UOp.const(0.0, dtypes.float32))
      local_var = local_var + d * d
    st_var = smem_var[tid].store(local_var)
    sm_var = smem_var.after(st_var.barrier())
    vtot = sm_var[0].load()
    for j in range(1, threads): vtot = vtot + sm_var[j].load()
    var = vtot * UOp.const(1.0 / N, dtypes.float32)
    inv = (var + UOp.const(eps, dtypes.float32)).sqrt().reciprocal()
    outf = out.reshape(rows * N)
    stores = []
    for s, (v, valid) in enumerate(vals):
      idx = tid + s * threads
      wv = wf.index(idx.valid(valid)).load()
      bv = bf.index(idx.valid(valid)).load()
      y = (v - mean) * inv * wv + bv
      if act == "silu":
        y = y * (UOp.const(1.0, dtypes.float32) + (y * UOp.const(-1.0, dtypes.float32)).exp()).reciprocal()
      elif act == "relu":
        y = y.maximum(UOp.const(0.0, dtypes.float32))
      stores.append(outf.index((row * N + idx).valid(valid)).store(y))
    sink = UOp.group(*stores)
    return sink.end(tid).end(row).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel

def _layer_norm_f32(x:Tensor, weight:Tensor|None, bias:Tensor|None, eps:float=1e-6, act:str|None=None) -> Tensor:
  if _cpu_fast_device(x) and x.dtype == dtypes.float32 and weight is not None and bias is not None and x.ndim >= 1:
    N = x.shape[-1]
    lead = x.shape[:-1]
    rows = prod(lead) if lead else 1
    xt, xn = _cpu_arr(x.reshape(rows, N))
    wt, wn = _cpu_arr(weight.reshape(N))
    bt, bn = _cpu_arr(bias.reshape(N))
    ot, on = _cpu_empty((rows, N))
    mean = xn.mean(axis=-1, keepdims=True)
    d = xn - mean
    var = (d * d).mean(axis=-1, keepdims=True)
    y_np = d / np.sqrt(var + np.float32(eps)) * wn + bn
    if act == "silu": y_np = y_np / (np.float32(1.0) + np.exp(-y_np))
    elif act == "relu": y_np = np.maximum(y_np, np.float32(0.0))
    on[...] = y_np
    return ot.reshape(*lead, N)
  if not _fp32_fast_device(x) or x.dtype != dtypes.float32 or weight is None or bias is None or x.ndim < 1 or x.shape[-1] > 2048:
    y = x.layernorm(axis=-1, eps=eps)
    if weight is not None: y = y * weight
    if bias is not None: y = y + bias
    if act == "silu": y = y.silu()
    elif act == "relu": y = y.relu()
    return y
  N = x.shape[-1]
  lead = x.shape[:-1]
  rows = prod(lead) if lead else 1
  x2 = _contig_f32(x.reshape(rows, N))
  w2 = _contig_f32(weight.reshape(N))
  b2 = _contig_f32(bias.reshape(N))
  out = Tensor.empty(rows, N, dtype=dtypes.float32, device=x.device)
  y = Tensor.custom_kernel(out, x2, w2, b2, fxn=_fp32_layernorm_kernel(rows, N, float(eps), act))[0]
  return y.reshape(*lead, N)

def _layer_norm_mod(m, x:Tensor) -> Tensor:
  return _layer_norm_f32(x, m.weight, m.bias, m.eps)

class Linear:
  """Inference-friendly Linear: same (out,in) parameter layout for loading, but can be
  pre-transposed to contiguous (in,out) with optimize() which is ~1.7x faster on CUDA."""
  def __init__(self, in_features:int, out_features:int, bias:bool=True):
    bound = 1 / math.sqrt(in_features)
    self.weight = Tensor.uniform(out_features, in_features, low=-bound, high=bound)
    self.bias = Tensor.uniform(out_features, low=-bound, high=bound) if bias else None
    self._optimized = False
    self._half = False
    self._wmma = False

  def __call__(self, x:Tensor, residual:Tensor|None=None) -> Tensor:
    if self._optimized:
      if self._half:
        if self._wmma:
          return _RK.wmma_linear(x, self._w_nk, self.bias, residual=residual)
        y = x.half().dot(self.weight, dtype=dtypes.float32) + self.bias if self.bias is not None else x.half().dot(self.weight, dtype=dtypes.float32)
        return y + residual if residual is not None else y
      return _linear_f32(x, self.weight, self.bias, residual=residual)
    y = x.linear(self.weight.transpose(), self.bias)
    return y + residual if residual is not None else y

  def optimize(self, half:bool=False) -> None:
    if self._optimized: return
    if half and _use_rfdetr_wmma(self.weight):
      self._w_nk = self.weight.half().contiguous().realize()
      self.weight = self._w_nk
      if self.bias is not None: self.bias = self.bias.contiguous().realize()
      self._half, self._wmma, self._optimized = True, True, True
      return
    w = self.weight.transpose().contiguous()
    self.weight = (w.half() if half else w).contiguous().realize()
    if self.bias is not None: self.bias = self.bias.contiguous().realize()
    self._half, self._wmma, self._optimized = half, False, True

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
  seg_blocks: int | None = None          # defaults to dec_layers like the reference head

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
SEG_NANO_CONFIG = RFDETRConfig(name="rf-detr-seg-nano", patch_size=12, num_windows=1, resolution=312,
                                positional_encoding_size=26, dec_layers=4, num_queries=100, num_select=100,
                                segmentation_head=True)
SEG_SMALL_CONFIG = RFDETRConfig(name="rf-detr-seg-small", patch_size=12, num_windows=2, resolution=384,
                                 positional_encoding_size=32, dec_layers=4, num_queries=100, num_select=100,
                                 segmentation_head=True)
SEG_MEDIUM_CONFIG = RFDETRConfig(name="rf-detr-seg-medium", patch_size=12, num_windows=2, resolution=432,
                                  positional_encoding_size=36, dec_layers=5, num_queries=200, num_select=200,
                                  segmentation_head=True)
# HF published Seg-Large checkpoint uses 300 queries (the v1.14.2 Python config default of 200 does not fit its 3900-row refpoint_embed).
SEG_LARGE_CONFIG = RFDETRConfig(name="rf-detr-seg-large", patch_size=12, num_windows=2, resolution=504,
                                 positional_encoding_size=42, dec_layers=5, num_queries=300, num_select=300,
                                 segmentation_head=True)
SEG_XLARGE_CONFIG = RFDETRConfig(name="rf-detr-seg-xlarge", patch_size=12, num_windows=2, resolution=624,
                                  positional_encoding_size=52, dec_layers=6, num_queries=300, num_select=300,
                                  segmentation_head=True)
SEG_2XLARGE_CONFIG = RFDETRConfig(name="rf-detr-seg-2xlarge", patch_size=12, num_windows=2, resolution=768,
                                   positional_encoding_size=64, dec_layers=6, num_queries=300, num_select=300,
                                   segmentation_head=True)
CONFIGS = {"rf-detr-nano": NANO_CONFIG, "rf-detr-small": SMALL_CONFIG, "rf-detr-medium": MEDIUM_CONFIG, "rf-detr-large": LARGE_CONFIG,
           "rf-detr-seg-nano": SEG_NANO_CONFIG, "rf-detr-seg-small": SEG_SMALL_CONFIG,
           "rf-detr-seg-medium": SEG_MEDIUM_CONFIG, "rf-detr-seg-large": SEG_LARGE_CONFIG,
           "rf-detr-seg-xlarge": SEG_XLARGE_CONFIG, "rf-detr-seg-2xlarge": SEG_2XLARGE_CONFIG}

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
_FREQ_CACHE: dict[tuple[int, float], Tensor] = {}
def _sine_frequencies(dim:int, temperature:float=10000.0) -> Tensor:
  # matches torch: (10000 ** (2 * (arange(dim) // 2) / dim))
  if (key := (dim, temperature)) not in _FREQ_CACHE:
    d = np.arange(dim, dtype=np.float32) // 2
    freqs = np.power(np.float32(temperature), (2.0 * d / np.float32(dim)).astype(np.float32)).astype(np.float32)
    _FREQ_CACHE[key] = Tensor(freqs)
  return _FREQ_CACHE[key]

class MLP:
  """Linear stack with ReLU between layers (RF-DETR `models.math.MLP`)."""
  def __init__(self, input_dim:int, hidden_dim:int, output_dim:int, num_layers:int):
    self.num_layers = num_layers
    h = [hidden_dim] * (num_layers - 1)
    self.layers = [Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])]

  def __call__(self, x:Tensor) -> Tensor:
    for i, layer in enumerate(self.layers): x = _linear_relu(x, layer) if i < self.num_layers - 1 else layer(x)
    return x

class ChannelLayerNorm:
  """LayerNorm over the channel axis of an NCHW tensor (eps=1e-6)."""
  def __init__(self, num_channels:int, eps:float=1e-6):
    self.weight = Tensor.ones(num_channels)
    self.bias = Tensor.zeros(num_channels)
    self.eps = eps

  def __call__(self, x:Tensor) -> Tensor:
    y = _layer_norm_f32(x.permute(0, 2, 3, 1), self.weight, self.bias, self.eps)
    return y.permute(0, 3, 1, 2)

def _meshgrid_ij(width:int, height:int) -> tuple[Tensor, Tensor]:
  ys = Tensor.arange(height, dtype=dtypes.float32)
  xs = Tensor.arange(width, dtype=dtypes.float32)
  grid_y = ys.reshape(height, 1).expand(height, width)
  grid_x = xs.reshape(1, width).expand(height, width)
  return grid_y, grid_x

@functools.cache
def _topk_perm_kernel(out:UOp, scores:UOp, B:int, N:int) -> UOp:
  """Rank each score against all the others and scatter the token index to its rank slot.
  One kernel, O(N^2) comparisons; returns the full sorted permutation (N per batch)."""
  b = UOp.range(B, 0, AxisType.WEAK)
  i = UOp.range(N, 1, AxisType.WEAK)
  j = UOp.range(N, 2, AxisType.WEAK)
  si, sj = scores[b, i], scores[b, j]
  better = (sj > si) | ((sj == si) & (j < i))
  rank = better.cast(dtypes.int32).reduce(j, arg=Ops.ADD)
  return out[b, rank].store(i.cast(dtypes.int32)).end(i, b).sink(arg=KernelInfo(f"topk_perm_{B}_{N}"))

def _fast_topk_indices(scores:Tensor, k:int) -> Tensor:
  """(B,N) scores -> (B,k) int32 top-k indices, descending by score, ties by lower index."""
  B, N = scores.shape
  out = Tensor.empty(B, N, dtype=dtypes.int32, device=scores.device)
  out, *_ = Tensor.custom_kernel(out, scores, fxn=functools.partial(_topk_perm_kernel, B=B, N=N))
  return out[:, :k]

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
    self._optimized, self._half, self._wmma = False, False, False

  def optimize(self, half:bool=False) -> None:
    if self._optimized: return
    # patch conv (kernel=stride=patch) is exactly a patchify + GEMM: (B, N, C*ps*ps) @ (C*ps*ps, hidden)
    if half and _use_rfdetr_wmma(self.projection.weight):
      self._w_nk = self.projection.weight.reshape(self.projection.weight.shape[0], -1).half().contiguous().realize()
      self._b = self.projection.bias.contiguous().realize() if self.projection.bias is not None else None
      self._half, self._wmma, self._optimized = True, True, True
      return
    w = self.projection.weight.reshape(self.projection.weight.shape[0], -1).transpose().contiguous()
    self._w = (w.half() if half else w).contiguous().realize()
    self._b = self.projection.bias.contiguous().realize() if self.projection.bias is not None else None
    self._half, self._wmma, self._optimized = half, False, True

  def __call__(self, pixel_values:Tensor) -> Tensor:
    if not self._optimized: return self.projection(pixel_values).flatten(2).transpose(1, 2)
    B, C, H, W = pixel_values.shape
    ps = self.projection.kernel_size[0]
    nh, nw = H // ps, W // ps
    x = pixel_values.reshape(B, C, nh, ps, nw, ps).permute(0, 2, 4, 1, 3, 5).reshape(B, nh * nw, C * ps * ps)
    if self._half:
      if self._wmma:
        return _RK.wmma_linear(x, self._w_nk, self._b)
      y = x.half().dot(self._w, dtype=dtypes.float32)
      return y + self._b if self._b is not None else y
    return _linear_f32(x, self._w, self._b)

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
    self._optimized, self._half, self._wmma = False, False, False

  def optimize(self, half:bool=False) -> None:
    if self._optimized: return
    # fuse Q/K/V into one matrix: one bigger GEMM instead of three
    if half and _use_rfdetr_wmma(self.query.weight):
      self._w_nk = Tensor.cat(self.query.weight, self.key.weight, self.value.weight, dim=0).half().contiguous().realize()
      self._b = Tensor.cat(self.query.bias, self.key.bias, self.value.bias, dim=0).contiguous().realize()
      self._half, self._wmma, self._optimized = True, True, True
      return
    w = Tensor.cat(self.query.weight, self.key.weight, self.value.weight, dim=0).transpose().contiguous()
    self._w = (w.half() if half else w).contiguous().realize()
    self._b = Tensor.cat(self.query.bias, self.key.bias, self.value.bias, dim=0).contiguous().realize()
    self._half, self._wmma, self._optimized = half, False, True

  def __call__(self, x:Tensor) -> Tensor:
    B, N, C = x.shape
    H, D = self.num_heads, self.head_dim
    if self._optimized and self._half and self._wmma and H * D == C and D % 8 == 0:
      q, k, v = _RK.wmma_proj_heads_f16(x, self._w_nk, self._b, H, 3)
      return _RK.flash_attn_fp16(q, k, v, 1.0 / math.sqrt(D))
    if self._optimized and not self._half and (_fp32_fast_device(x) or _cpu_fast_device(x)) and x.dtype == dtypes.float32 and H * D == C and D % 4 == 0 and C % 4 == 0:
      q3, k3, v3 = _qkv_linear_f32(x, self._w, self._b, H)
      q3, k3, v3 = q3.reshape(B * H, N, D), k3.reshape(B * H, N, D), v3.reshape(B * H, N, D)
      attn = _matmul_f32(q3, k3, trans_b=True)
      p = _softmax_f32(attn, scale=1.0 / math.sqrt(D))
      return _matmul_f32(p, v3, out_mode="attn_out", out_spec=(B, H, N, D), out_shape=(B, N, C))
    if self._optimized:
      y = x.half().dot(self._w, dtype=dtypes.float32) + self._b if self._half else _linear_f32(x, self._w, self._b)
      if self._half: y = y.half()
      q, k, v = y[:, :, :C], y[:, :, C:2 * C], y[:, :, 2 * C:]
    else:
      q, k, v = self.query(x), self.key(x), self.value(x)
    q = q.reshape(B, N, H, D).permute(0, 2, 1, 3)
    k = k.reshape(B, N, H, D).permute(0, 2, 1, 3)
    v = v.reshape(B, N, H, D).permute(0, 2, 1, 3)
    if self._half:
      attn = q.dot(k.transpose(-2, -1), dtype=dtypes.float32) / math.sqrt(D)
      out = attn.softmax(axis=-1).half().dot(v, dtype=dtypes.float32)
      out = out.contiguous()
    elif _fp32_fast_device(q):
      attn = _matmul_f32(q, k, trans_b=True)
      out = _matmul_f32(_softmax_f32(attn, scale=1.0 / math.sqrt(D)), v)
    else:
      attn = (q @ k.transpose(-2, -1)) / math.sqrt(D)
      out = attn.softmax(axis=-1) @ v
    return out.permute(0, 2, 1, 3).reshape(B, N, C)

class Dinov2SelfOutput:
  def __init__(self, hidden_size:int): self.dense = Linear(hidden_size, hidden_size, bias=True)
  def __call__(self, x:Tensor, residual:Tensor|None=None) -> Tensor: return self.dense(x, residual=residual)

class Dinov2Attention:
  def __init__(self, hidden_size:int, num_heads:int):
    self.attention = Dinov2SelfAttention(hidden_size, num_heads)
    self.output = Dinov2SelfOutput(hidden_size)
  def __call__(self, x:Tensor, residual:Tensor|None=None) -> Tensor: return self.output(self.attention(x), residual=residual)

class Dinov2MLP:
  def __init__(self, hidden_size:int, mlp_ratio:int=4):
    self.fc1 = Linear(hidden_size, hidden_size * mlp_ratio, bias=True)
    self.fc2 = Linear(hidden_size * mlp_ratio, hidden_size, bias=True)
  def __call__(self, x:Tensor, residual:Tensor|None=None) -> Tensor:
    if self.fc1._optimized and self.fc1._half and self.fc1._wmma and self.fc2._optimized and self.fc2._wmma:
      return self.fc2(_linear_gelu_f32(x, self.fc1), residual=residual)
    if self.fc1._optimized and not self.fc1._half and self.fc2._optimized and not self.fc2._half and (_fp32_fast_device(x) or _cpu_fast_device(x)):
      return _linear_f32(_linear_gelu_f32(x, self.fc1), self.fc2.weight, self.fc2.bias, residual=residual)
    y = self.fc2(self.fc1(x).gelu(approximate="none"))
    return y + residual if residual is not None else y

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
    self._scales_folded = False

  def __call__(self, hidden_states:Tensor, run_full_attention:bool) -> Tensor:
    shortcut = hidden_states
    nw2 = self.num_windows ** 2
    if self._scales_folded:
      if run_full_attention:
        bw, t, c = hidden_states.shape
        hidden_states = hidden_states.reshape(bw // nw2, nw2 * t, c)
      res = shortcut.reshape(*hidden_states.shape)
      attn = self.attention(_layer_norm_mod(self.norm1, hidden_states), residual=res)
      if run_full_attention:
        attn = attn.reshape(*shortcut.shape)
      return self.mlp(_layer_norm_mod(self.norm2, attn), residual=attn)
    if run_full_attention:
      bw, t, c = hidden_states.shape
      hidden_states = hidden_states.reshape(bw // nw2, nw2 * t, c)
    attn = self.attention(_layer_norm_mod(self.norm1, hidden_states))
    if run_full_attention:
      bw, t, c = hidden_states.shape
      attn = attn.reshape(bw * nw2, t // nw2, c)
    attn = self.layer_scale1(attn)
    hidden_states = attn + shortcut
    out = self.layer_scale2(self.mlp(_layer_norm_mod(self.norm2, hidden_states)))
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
        x = _layer_norm_mod(layernorm, hidden_states)[:, cfg.num_register_tokens + 1:]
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
    self._optimized, self._half, self._wmma = False, False, False

  def optimize(self, half:bool=False) -> None:
    if self._optimized: return
    w = self.conv.weight  # (out, in, k, k)
    out_c, in_c, k, _ = w.shape
    assert self.conv.stride == (1, 1) or self.conv.stride == 1, "optimized ConvX only supports stride 1"
    if half and _use_rfdetr_wmma(w) and k in (1, 3):
      if k == 1:
        self._w_nk = w.reshape(out_c, in_c).half().contiguous().realize()
      else:
        self._w_ohwi = w.permute(0, 2, 3, 1).half().contiguous().realize()
      self._k = k
      self._half, self._wmma, self._optimized = True, True, True
      return
    if k == 1:
      wm = w.reshape(out_c, in_c).transpose().contiguous()                 # (in, out)
    elif k == 3:
      # patches are laid out as (kh, kw, in) -> weight (kh, kw, in, out)
      wm = w.permute(2, 3, 1, 0).reshape(k * k * in_c, out_c).contiguous()
    else:
      return
    self._w = (wm.half() if half else wm).contiguous().realize()
    self._half, self._wmma, self._optimized = half, False, True

  def forward_nhwc(self, x:Tensor) -> Tensor:
    if self._k == 1:
      out = _RK.wmma_linear(x, self._w_nk)
    else:
      out = _RK.wmma_conv3x3_nhwc(x, self._w_ohwi)
    if self.bn is not None:
      return _layer_norm_f32(out, self.bn.weight, self.bn.bias, self.bn.eps, act=self.act)
    if self.act == "silu": return out.silu()
    if self.act == "relu": return out.relu()
    raise ValueError(f"unsupported activation {self.act}")

  def __call__(self, x:Tensor) -> Tensor:
    if self._optimized and self._wmma:
      return self.forward_nhwc(x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2)
    if not self._optimized:
      out = self.conv(x)
      if self.bn is not None: out = self.bn(out)
    else:
      B, C, H, W = x.shape
      out_c = self._w.shape[1]
      xh = x.half() if self._half else x
      if self._w.shape[0] == C:
        xm = xh.permute(0, 2, 3, 1).reshape(B * H * W, C).contiguous()
      else:
        # 3x3 conv stride 1 pad 1 via im2col + GEMM (Tensor Cores in fp16)
        xp = xh.pad(((0, 0), (0, 0), (1, 1), (1, 1))).permute(0, 2, 3, 1)   # B, H+2, W+2, C
        patches = Tensor.cat(*[xp[:, i:i + H, j:j + W, :] for i in range(3) for j in range(3)], dim=-1)
        xm = patches.reshape(B * H * W, 9 * C).contiguous()
      y = xm.dot(self._w, dtype=dtypes.float32) if self._half else _linear_f32(xm, self._w, None)
      out = y.reshape(B, H, W, out_c)
      if self.bn is not None:
        return _layer_norm_f32(out, self.bn.weight, self.bn.bias, self.bn.eps, act=self.act).permute(0, 3, 1, 2)
      if self.act == "silu": out = out.silu()
      elif self.act == "relu": out = out.relu()
      else: raise ValueError(f"unsupported activation {self.act}")
      return out.permute(0, 3, 1, 2)
    if self.act == "silu": return out.silu()
    if self.act == "relu": return out.relu()
    raise ValueError(f"unsupported activation {self.act}")

class Bottleneck:
  def __init__(self, c1:int, c2:int, shortcut:bool=True, e:float=1.0, act:str="silu", layer_norm:bool=True):
    c_ = int(c2 * e)
    self.cv1 = ConvX(c1, c_, 3, 1, act=act, layer_norm=layer_norm)
    self.cv2 = ConvX(c_, c2, 3, 1, act=act, layer_norm=layer_norm)
    self.add = shortcut and c1 == c2

  def forward_nhwc(self, x:Tensor) -> Tensor:
    out = self.cv2.forward_nhwc(self.cv1.forward_nhwc(x))
    return x + out if self.add else out

  def __call__(self, x:Tensor) -> Tensor:
    out = self.cv2(self.cv1(x))
    return x + out if self.add else out

class C2f:
  def __init__(self, c1:int, c2:int, n:int=1, shortcut:bool=False, e:float=0.5, act:str="silu", layer_norm:bool=True):
    self.c = int(c2 * e)
    self.cv1 = ConvX(c1, 2 * self.c, 1, 1, act=act, layer_norm=layer_norm)
    self.cv2 = ConvX((2 + n) * self.c, c2, 1, 1, act=act, layer_norm=layer_norm)
    self.m = [Bottleneck(self.c, self.c, shortcut, e=1.0, act=act, layer_norm=layer_norm) for _ in range(n)]

  def forward_nhwc(self, x:Tensor) -> Tensor:
    y = self.cv1.forward_nhwc(x)
    s0, s1 = _RK.nhwc_split2_f32(y)
    outs = [s0, s1]
    for m in self.m: outs.append(m.forward_nhwc(outs[-1]))
    return self.cv2.forward_nhwc(_RK.nhwc_cat_f32(outs))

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
    c2f, cln = self.stages[0]
    if c2f.cv1._optimized and c2f.cv1._wmma:
      # Keep the entire C2f + final ChannelLayerNorm in NHWC (no per-layer NCHW<->NHWC transposes, no im2col)
      xs_nhwc = [t.permute(0, 2, 3, 1).contiguous() for t in xs]
      feat_nhwc = xs_nhwc[0] if len(xs_nhwc) == 1 else _RK.nhwc_cat_f32(xs_nhwc)
      out_nhwc = c2f.forward_nhwc(feat_nhwc)
      out_nhwc = _layer_norm_f32(out_nhwc, cln.weight, cln.bias, cln.eps)
      return [out_nhwc.permute(0, 3, 1, 2)]
    feat = xs[0] if len(xs) == 1 else xs[0].cat(*xs[1:], dim=1)
    return [cln(c2f(feat))]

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
_POS_CACHE: dict[tuple[int, int, int], Tensor] = {}
_MAX_POS_CACHE = 16
def _cached_position_embedding(height:int, width:int, num_pos_feats:int) -> Tensor:
  if (key := (height, width, num_pos_feats)) not in _POS_CACHE:
    if len(_POS_CACHE) >= _MAX_POS_CACHE: del _POS_CACHE[next(iter(_POS_CACHE))]
    _POS_CACHE[key] = position_embedding_sine(height, width, num_pos_feats, normalize=True).contiguous().realize()
  return _POS_CACHE[key]

def _cached_proposals(h:int, w:int) -> tuple[Tensor, bool, Tensor|None]:
  """Numpy-computed encoder proposals grid (level 0, wh=0.05) and validity mask, cached per shape."""
  key = ("proposals", h, w)
  if key not in _PROPOSAL_CACHE:
    if len(_PROPOSAL_CACHE) >= _MAX_POS_CACHE: del _PROPOSAL_CACHE[next(iter(_PROPOSAL_CACHE))]
    gy, gx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    grid = np.stack([gx, gy], axis=-1)                                         # h,w,2
    scale = np.array([w, h], dtype=np.float32).reshape(1, 1, 2)
    prop_grid = (grid + np.float32(0.5)) / scale
    wh = np.full((h, w, 2), np.float32(0.05), dtype=np.float32)
    proposals = np.concatenate([prop_grid, wh], axis=-1).astype(np.float32).reshape(1, h * w, 4)
    valid = ((proposals > 0.01) & (proposals < 0.99)).all(axis=-1, keepdims=True)
    all_valid = bool(valid.all())
    _PROPOSAL_CACHE[key] = (Tensor(proposals), all_valid, None if all_valid else Tensor(valid))
  return _PROPOSAL_CACHE[key]
_PROPOSAL_CACHE: dict[tuple[str, int, int], tuple[Tensor, bool, Tensor|None]] = {}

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
    self._optimized = False
    self._half = False
    self._wmma = False

  def optimize(self, half:bool=False) -> None:
    if self._optimized: return
    C = self.embed_dim
    # fuse Q and K projection (same input in this decoder), keep V separate (its input is tgt without query_pos)
    if half and _use_rfdetr_wmma(self.in_proj_weight):
      self._wqk_nk = self.in_proj_weight[:2 * C].half().contiguous().realize()
      self._wv_nk = self.in_proj_weight[2 * C:].half().contiguous().realize()
      self._bqk = self.in_proj_bias[:2 * C].contiguous().realize()
      self._bv = self.in_proj_bias[2 * C:].contiguous().realize()
      self.out_proj.optimize(half)
      self._half, self._wmma, self._optimized = True, True, True
      return
    wqk = Tensor.cat(self.in_proj_weight[:C], self.in_proj_weight[C:2 * C], dim=0).transpose().contiguous()
    wv = self.in_proj_weight[2 * C:].transpose().contiguous()
    self._wqk = (wqk.half() if half else wqk).contiguous().realize()
    self._wv = (wv.half() if half else wv).contiguous().realize()
    self._bqk = self.in_proj_bias[:2 * C].contiguous().realize()
    self._bv = self.in_proj_bias[2 * C:].contiguous().realize()
    self.out_proj.optimize(half)
    self._half, self._wmma, self._optimized = half, False, True

  def __call__(self, q:Tensor, k:Tensor, v:Tensor) -> Tensor:
    B, N, C = q.shape
    hd = C // self.num_heads
    if self._optimized and self._half and self._wmma and hd % 8 == 0:
      qp, kp = _RK.wmma_proj_heads_f16(q, self._wqk_nk, self._bqk, self.num_heads, 2)
      vp, = _RK.wmma_proj_heads_f16(v, self._wv_nk, self._bv, self.num_heads, 1)
      return self.out_proj(_RK.flash_attn_fp16(qp, kp, vp, 1.0 / math.sqrt(hd)))
    def project(t:Tensor, w:Tensor, b:Tensor) -> Tensor:
      return t.linear(w, b).reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
    if self._optimized:
      if self._half:
        yqk = (q.half().dot(self._wqk, dtype=dtypes.float32) + self._bqk).half()
        yv = (v.half().dot(self._wv, dtype=dtypes.float32) + self._bv).half()
      else:
        yqk, yv = _linear_f32(q, self._wqk, self._bqk), _linear_f32(v, self._wv, self._bv)
      qp = yqk[:, :, :C].reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
      kp = yqk[:, :, C:].reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
      vp = yv.reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
    else:
      wq, wk, wv = self.in_proj_weight[:C].transpose(), self.in_proj_weight[C:2 * C].transpose(), self.in_proj_weight[2 * C:].transpose()
      bq, bk, bv = self.in_proj_bias[:C], self.in_proj_bias[C:2 * C], self.in_proj_bias[2 * C:]
      qp, kp, vp = project(q, wq, bq), project(k, wk, bk), project(v, wv, bv)
    if self._half:
      attn = qp.dot(kp.transpose(-2, -1), dtype=dtypes.float32) / math.sqrt(hd)
      out = attn.softmax(axis=-1).half().dot(vp, dtype=dtypes.float32)
      out = out.contiguous()  # keep the AV matmul separate from the head transpose/out_proj layout conversion
    elif _fp32_fast_device(qp) or _cpu_fast_device(qp):
      attn = _matmul_f32(qp, kp, trans_b=True)
      out = _matmul_f32(_softmax_f32(attn, scale=1.0 / math.sqrt(hd)), vp)
    else:
      attn = (qp @ kp.transpose(-2, -1)) / math.sqrt(hd)
      out = attn.softmax(axis=-1) @ vp
    return self.out_proj(out.permute(0, 2, 1, 3).reshape(B, N, C))

@functools.cache
def _fp32_deform_attn_kernel(B:int, Lq:int, C:int, H:int, hd:int, h:int, w:int, np_:int):
  Lin = h * w
  kname = f"fp32_deform_attn_{B}_{Lq}_{C}_{H}_{h}_{w}_{np_}"
  def kernel(out:UOp, val:UOp, grids:UOp, aw:UOp) -> UOp:
    bq = UOp.range(B * Lq, 0, AxisType.GLOBAL)
    tid = UOp.range(C, 1, AxisType.LOCAL)
    b, q = bq // Lq, bq % Lq
    hh, d = tid // hd, tid % hd
    valf, gf, awf, outf = val.reshape(B * Lin * C), grids.reshape(B * Lq * H * np_ * 2), aw.reshape(B * Lq * H * np_), out.reshape(B * Lq * C)
    f = lambda v: UOp.const(float(v), dtypes.float32)
    i0, i1 = UOp.const(0, dtypes.int32), UOp.const(1, dtypes.int32)
    acc = UOp.const(0.0, dtypes.float32)
    for p in range(np_):
      gbase = (((b * Lq + q) * H + hh) * np_ + p) * 2
      gx, gy = gf.index(gbase).load(), gf.index(gbase + 1).load()
      ix = ((gx + f(1.0)) * f(float(w)) - f(1.0)) * f(0.5)
      iy = ((gy + f(1.0)) * f(float(h)) - f(1.0)) * f(0.5)
      ixi, iyi = ix.cast(dtypes.int32), iy.cast(dtypes.int32)
      ix0 = (ix < ixi.cast(dtypes.float32)).where(ixi - i1, ixi)
      iy0 = (iy < iyi.cast(dtypes.float32)).where(iyi - i1, iyi)
      wx1, wy1 = ix - ix0.cast(dtypes.float32), iy - iy0.cast(dtypes.float32)
      wx0, wy0 = f(1.0) - wx1, f(1.0) - wy1
      ix1, iy1 = ix0 + i1, iy0 + i1
      def corner(ixc, iyc, wt):
        valid = (ixc >= i0) & (ixc < w) & (iyc >= i0) & (iyc < h)
        idx = (b * Lin + iyc * w + ixc) * C + hh * hd + d
        return wt * valf.index(idx.valid(valid)).load()
      sv = corner(ix0, iy0, wx0 * wy0) + corner(ix1, iy0, wx1 * wy0) + corner(ix0, iy1, wx0 * wy1) + corner(ix1, iy1, wx1 * wy1)
      awv = awf.index(((b * Lq + q) * H + hh) * np_ + p).load()
      acc = acc + awv * sv
    return outf.index(bq * C + tid).store(acc).end(tid).end(bq).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel

def _deform_attn_f32(value:Tensor, grids:Tensor, aw:Tensor, B:int, Lq:int, C:int, H:int, hd:int, h:int, w:int, np_:int) -> Tensor:
  out = Tensor.empty(B, Lq, C, dtype=dtypes.float32, device=value.device)
  return Tensor.custom_kernel(out, _contig_f32(value), _contig_f32(grids), _contig_f32(aw),
                              fxn=_fp32_deform_attn_kernel(B, Lq, C, H, hd, h, w, np_))[0]

def _deform_attn_cpu(value:Tensor, grids:Tensor, aw:Tensor, B:int, Lq:int, C:int, H:int, hd:int, h:int, w:int, np_:int) -> Tensor:
  vt, vn = _cpu_arr(value.reshape(B, h * w, C))
  gt, gn = _cpu_arr(grids.reshape(B, Lq, H, np_, 2))
  at, an = _cpu_arr(aw.reshape(B, Lq, H, np_))
  ot, on = _cpu_empty((B, Lq, C))
  vals = vn.reshape(B, h, w, H, hd)
  gx, gy = gn[..., 0], gn[..., 1]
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
  out = (acc * an[..., None]).sum(axis=3).reshape(B, Lq, C)
  on[...] = out
  return ot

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
    aw = _softmax_f32(aw, axis=-1)

    hd = C // self.n_heads
    if _cpu_fast_device(query) and query.dtype == dtypes.float32 and value.dtype == dtypes.float32 and self.n_levels == 1:
      h, w = spatial_shapes[0]
      grids = (2 * sampling_locations - 1).reshape(B, Lq, self.n_heads, self.n_points, 2)
      aws = aw.reshape(B, Lq, self.n_heads, self.n_points)
      out = _deform_attn_cpu(value, grids, aws, B, Lq, C, self.n_heads, hd, h, w, self.n_points)
      return self.output_proj(out)
    if _fp32_fast_device(query) and query.dtype == dtypes.float32 and value.dtype == dtypes.float32 and self.n_levels == 1:
      h, w = spatial_shapes[0]
      grids = (2 * sampling_locations - 1).reshape(B, Lq, self.n_heads, self.n_points, 2)
      aws = aw.reshape(B, Lq, self.n_heads, self.n_points)
      out = _deform_attn_f32(value, grids, aws, B, Lq, C, self.n_heads, hd, h, w, self.n_points)
      return self.output_proj(out)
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
    tgt = _layer_norm_mod(self.norm1, tgt + self.self_attn(q, k, tgt))
    tgt = _layer_norm_mod(self.norm2, tgt + self.cross_attn(tgt + query_pos, reference_points, memory, spatial_shapes))
    tgt = _layer_norm_mod(self.norm3, self.linear2(_linear_relu(tgt, self.linear1), residual=tgt))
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
      if self.norm is not None: output = _layer_norm_mod(self.norm, output)
      return output, refpoints_unsigmoid.unsqueeze(0)
    intermediates = []
    for layer in self.layers:
      output = layer(output, memory, query_pos, refpoints_input, spatial_shapes)
      intermediates.append(_layer_norm_mod(self.norm, output) if self.norm is not None else output)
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

    # gen_encoder_output_proposals (unpadded, unsigmoid=False), cached per shape
    proposals_c, all_valid, valid_mask = _cached_proposals(h, w)
    proposals = proposals_c.expand(B, h * w, 4)
    if all_valid:
      output_memory = memory
    else:
      proposals = valid_mask.where(proposals, 0.0)
      output_memory = valid_mask.where(memory, 0.0)

    # two-stage query selection (group 0 only at inference)
    prenorm = self.enc_output[0](output_memory)
    enc_logits = self.enc_out_class_embed[0](_layer_norm_mod(self.enc_output_norm[0], prenorm))
    # keep the class-embed GEMM separate: tinygrad otherwise fuses the following max reduction
    # into the dot and drops Tensor Core lowering, making it ~30x slower
    scores = enc_logits.contiguous().max(axis=-1)                      # B, h*w
    topk = min(cfg.num_queries, h * w)
    idx = _fast_topk_indices(scores, topk)
    idx3 = idx.reshape(B, topk, 1).expand(B, topk, C)
    prenorm_sel = prenorm.gather(1, idx3)
    proposals_sel = proposals.gather(1, idx.reshape(B, topk, 1).expand(B, topk, 4))
    memory_ts = _layer_norm_mod(self.enc_output_norm[0], prenorm_sel)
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

    hs, references = self.decoder(tgt, memory, lvl_pos_embed, refpoints_unsigmoid, [(h, w)], return_intermediates=return_intermediates)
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
@functools.cache
def _fp32_dwconv3x3_kernel(B:int, H:int, W:int, C:int):
  P = 4
  WPB = (W + P - 1) // P
  nblocks = B * H * WPB
  kname = f"fp32_dwconv3x3_{B}_{H}_{W}_{C}"
  def kernel(out:UOp, x:UOp, w:UOp, bias:UOp) -> UOp:
    blk = UOp.range(nblocks, 0, AxisType.GLOBAL)
    c = UOp.range(C, 1, AxisType.LOCAL)
    hwpb = H * WPB
    bt, rem = blk // hwpb, blk % hwpb
    hh, wb = rem // WPB, rem % WPB
    w0 = wb * P
    xf, of, wf, bf = x.reshape(B * H * W * C), out.reshape(B * H * W * C), w.reshape(9 * C), bias.reshape(C)
    wt = [wf.index(k * C + c).load() for k in range(9)]
    bv = bf.index(c).load()
    i0, i1 = UOp.const(0, dtypes.int32), UOp.const(1, dtypes.int32)
    stores = []
    for p in range(P):
      ww = w0 + p
      vw = ww < W
      acc = bv
      for k in range(9):
        kh, kw = k // 3 - 1, k % 3 - 1
        ih, iw = hh + kh, ww + kw
        valid = vw & (ih >= i0) & (ih < H) & (iw >= i0) & (iw < W)
        idx = ((bt * H + ih) * W + iw) * C + c
        acc = acc + wt[k] * xf.index(idx.valid(valid)).load()
      stores.append(of.index((((bt * H + hh) * W + ww) * C + c).valid(vw)).store(acc))
    sink = UOp.group(*stores).end(c).end(blk)
    return sink.sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel

def _dwconv3x3_f32(x:Tensor, w:Tensor, bias:Tensor) -> Tensor:
  B, H, W, C = x.shape
  out = Tensor.empty(B, H, W, C, dtype=dtypes.float32, device=x.device)
  return Tensor.custom_kernel(out, _contig_f32(x), _contig_f32(w), _contig_f32(bias),
                              fxn=_fp32_dwconv3x3_kernel(B, H, W, C))[0]

def _dwconv3x3_cpu(x:Tensor, w:Tensor, bias:Tensor) -> Tensor:
  B, H, W, C = x.shape
  xt, xn = _cpu_arr(x)
  wt, wn = _cpu_arr(w.reshape(9, C))
  bt, bn = _cpu_arr(bias.reshape(C))
  ot, on = _cpu_empty((B, H, W, C))
  xp = np.pad(xn, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
  on.fill(0)
  for i in range(9):
    kh, kw = i // 3, i % 3
    on += xp[:, kh:kh + H, kw:kw + W, :] * wn[i]
  on += bn
  return ot

class DepthwiseConvBlock:
  """ConvNeXt block without MLP subnet from rfdetr.models.heads.segmentation."""
  def __init__(self, dim:int):
    self.dim = dim
    self.dwconv = Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
    self.norm = LayerNorm(dim, eps=1e-6)
    self.pwconv1 = Linear(dim, dim)
    self._optimized, self._half = False, False

  def optimize(self, half:bool=False) -> None:
    if self._optimized: return
    self.pwconv1.optimize(half)
    # (C,1,3,3) -> nine (1,1,1,C) per-tap channel broadcasts for an NHWC depthwise conv
    w = self.dwconv.weight.reshape(self.dim, 9)
    self._dw_w = [w[:, i].reshape(1, 1, 1, self.dim).contiguous().realize() for i in range(9)]
    self._dw_wt = w.transpose().contiguous().realize()
    self._dw_b = self.dwconv.bias.reshape(1, 1, 1, self.dim).contiguous().realize()
    self._half, self._optimized = half, True

  def forward_nhwc(self, x:Tensor) -> Tensor:
    B, H, W, C = x.shape
    if _cpu_fast_device(x) and x.dtype == dtypes.float32 and C <= 1024:
      y = _dwconv3x3_cpu(x, self._dw_wt, self.dwconv.bias)
    elif _fp32_fast_device(x) and x.dtype == dtypes.float32 and C <= 1024:
      y = _dwconv3x3_f32(x, self._dw_wt, self.dwconv.bias)
    else:
      xp = x.pad(((0, 0), (1, 1), (1, 1), (0, 0)))
      y = xp[:, 0:H, 0:W, :] * self._dw_w[0]
      for i in range(1, 9):
        kh, kw = i // 3, i % 3
        y = y + xp[:, kh:kh + H, kw:kw + W, :] * self._dw_w[i]
      y = y + self._dw_b
    y = _layer_norm_mod(self.norm, y)
    return _linear_gelu_f32(y, self.pwconv1, residual=x)

  def __call__(self, x:Tensor) -> Tensor:
    if self._optimized:
      return self.forward_nhwc(x.permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2)
    inp = x
    x = self.dwconv(x)                          # N,C,H,W
    x = x.permute(0, 2, 3, 1)                    # N,H,W,C
    x = _layer_norm_mod(self.norm, x)
    x = self.pwconv1(x)
    x = x.gelu(approximate="none")
    x = x.permute(0, 3, 1, 2)
    return x + inp

class SegMLPBlock:
  """RF-DETR segmentation query MLP block with residual connection."""
  def __init__(self, dim:int):
    self.norm_in = LayerNorm(dim)
    # index 1 stays unused to match the reference ModuleList [Linear, GELU, Linear] state-dict keys
    self.layers = [Linear(dim, dim * 4), None, Linear(dim * 4, dim)]

  def __call__(self, x:Tensor) -> Tensor:
    inp = x
    x = _layer_norm_mod(self.norm_in, x)
    x = _linear_gelu_f32(x, self.layers[0])
    x = self.layers[2](x)
    return x + inp

class SegmentationHead:
  def __init__(self, in_dim:int, num_blocks:int, bottleneck_ratio:int|None=1, downsample_ratio:int=4):
    self.downsample_ratio = downsample_ratio
    self.interaction_dim = in_dim // bottleneck_ratio if bottleneck_ratio is not None else in_dim
    self.blocks = [DepthwiseConvBlock(in_dim) for _ in range(num_blocks)]
    self.spatial_features_proj = Conv2d(in_dim, self.interaction_dim, kernel_size=1, bias=True) \
      if bottleneck_ratio is not None else None
    self.query_features_block = SegMLPBlock(in_dim)
    self.query_features_proj = Linear(in_dim, self.interaction_dim) if bottleneck_ratio is not None else None
    self.bias = Tensor.zeros(1)
    self._optimized, self._half, self._wmma = False, False, False

  def optimize(self, half:bool=False) -> None:
    if self._optimized: return
    for block in self.blocks: block.optimize(half)
    self.query_features_block.layers[0].optimize(half)
    self.query_features_block.layers[2].optimize(half)
    if self.query_features_proj is not None: self.query_features_proj.optimize(half)
    wmma = half and _use_rfdetr_wmma(self.bias)
    if self.spatial_features_proj is not None:
      out_c, in_c = self.spatial_features_proj.weight.shape[:2]
      if wmma:
        self._spatial_w_nk = self.spatial_features_proj.weight.reshape(out_c, in_c).half().contiguous().realize()
      else:
        w = self.spatial_features_proj.weight.reshape(out_c, in_c).transpose().contiguous()  # (in,out)
        self._spatial_w = (w.half() if half else w).contiguous().realize()
      self._spatial_b = self.spatial_features_proj.bias.contiguous().realize()
    self.bias = self.bias.contiguous().realize()
    self._half, self._wmma, self._optimized = half, wmma, True

  def __call__(self, spatial_features:Tensor, query_features, image_size:tuple[int, int]) -> Tensor:
    if isinstance(query_features, (list, tuple)): query_features = query_features[-1]
    th, tw = image_size[0] // self.downsample_ratio, image_size[1] // self.downsample_ratio
    if not self._optimized:
      x = spatial_features.interpolate(size=(th, tw), mode="linear", align_corners=False)
      for block in self.blocks: x = block(x)
      if self.spatial_features_proj is not None: x = self.spatial_features_proj(x)
      qf = self.query_features_block(query_features)
      if self.query_features_proj is not None: qf = self.query_features_proj(qf)
      B, N, C = qf.shape
      H, W = x.shape[2:]
      mask_logits = qf.matmul(x.reshape(B, C, H * W)).reshape(B, N, H, W)
      return mask_logits + self.bias

    x = spatial_features.interpolate(size=(th, tw), mode="linear", align_corners=False)
    x = x.permute(0, 2, 3, 1).contiguous()                      # NHWC for the ConvNeXt blocks
    for block in self.blocks: x = block.forward_nhwc(x)
    B, H, W, C = x.shape
    xm = x.reshape(B * H * W, C)
    if self.spatial_features_proj is not None:
      if self._half and self._wmma: y = _RK.wmma_linear(xm, self._spatial_w_nk, self._spatial_b)
      elif self._half: y = xm.half().dot(self._spatial_w, dtype=dtypes.float32) + self._spatial_b
      else: y = _linear_f32(xm, self._spatial_w, self._spatial_b)
      sp = y.reshape(B, H, W, self.interaction_dim)
    else:
      sp = x
    qf = self.query_features_block(query_features)
    if self.query_features_proj is not None: qf = self.query_features_proj(qf)
    B, N, C = qf.shape
    if self._half and self._wmma and B == 1:
      return _RK.wmma_linear(qf[0], sp.reshape(H * W, C), self.bias, scalar_bias=True).reshape(1, N, H, W)
    sp_t = sp.reshape(B, H * W, C).transpose(1, 2).contiguous()  # B,C,HW
    if self._half:
      mask_logits = qf.half().dot(sp_t.half(), dtype=dtypes.float32).reshape(B, N, H, W)
    else:
      mask_logits = _matmul_f32(qf, sp_t).reshape(B, N, H, W)
    return mask_logits + self.bias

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
    if (not return_intermediates and _cpu_numpy_path_device(pixel_values) and getattr(self, "_optimized", False)
        and not getattr(self, "_half", False) and pixel_values.dtype == dtypes.float32):
      from extra.models.rfdetr_cpu import forward_cpu_numpy
      return forward_cpu_numpy(self, pixel_values)
    raw_feats = self.backbone[0](pixel_values)
    B, _, h, w = raw_feats[0].shape
    pos = [_cached_position_embedding(h, w, cfg.hidden_dim // 2).expand(B, -1, -1, -1)]
    if cfg.segmentation_head:
      out, hs_final = self.transformer(raw_feats, pos, self.refpoint_embed.weight, self.query_feat.weight,
                                       self.class_embed, self.bbox_embed, return_intermediates=return_intermediates,
                                       return_hidden=True)
      out["pred_masks"] = self.segmentation_head(raw_feats[0], hs_final, (cfg.resolution, cfg.resolution))
      return out
    return self.transformer(raw_feats, pos, self.refpoint_embed.weight, self.query_feat.weight,
                            self.class_embed, self.bbox_embed, return_intermediates=return_intermediates)

  def optimize(self, half:bool=False) -> None:
    """Inference optimization: fold DINOv2 LayerScales into the adjacent projections,
    fuse QKV projections and store linear weights pre-transposed contiguous (in,out).
    With half=True weights are stored fp16 and matmuls run on Tensor Cores with fp32
    accumulation; ~1.7x faster GEMMs (fp32 layout) and much more with fp16 Tensor Cores."""
    if half:
      from tinygrad.helpers import TC_OPT
      TC_OPT.value = 2  # allow padded swizzles for Tensor Cores (WMMA m16n8k8 on sm_75)
    # precompute/cache the shape-only tensors before any TinyJit/CUDA graph capture
    grid = self.cfg.resolution // self.cfg.patch_size
    _cached_position_embedding(grid, grid, self.cfg.hidden_dim // 2).realize()
    p_const, all_valid, valid_mask = _cached_proposals(grid, grid)
    p_const.realize()
    if valid_mask is not None: valid_mask.realize()
    _sine_frequencies(self.cfg.hidden_dim // 2).realize()
    def visit(obj, seen:set[int]):
      if id(obj) in seen or isinstance(obj, (Tensor, int, float, str, bool, type(None), DType)): return []
      seen.add(id(obj))
      found = [obj]
      if isinstance(obj, (list, tuple)):
        for v in obj: found += visit(v, seen)
      elif isinstance(obj, dict):
        for v in obj.values(): found += visit(v, seen)
      elif hasattr(obj, "__dict__"):
        for v in obj.__dict__.values(): found += visit(v, seen)
      return found
    objects = visit(self, set())
    # fold layer scales first (while linear weights still have (out,in) layout)
    for obj in objects:
      if isinstance(obj, WindowedDinov2Layer) and not obj._scales_folded:
        for linear, scale in ((obj.attention.output.dense, obj.layer_scale1.lambda1), (obj.mlp.fc2, obj.layer_scale2.lambda1)):
          linear.weight = (linear.weight * scale[:, None]).contiguous().realize()
          if linear.bias is not None: linear.bias = (linear.bias * scale).contiguous().realize()
        obj._scales_folded = True
    for obj in objects:
      if isinstance(obj, (Dinov2SelfAttention, MultiheadAttention)): obj.optimize(half)
      elif isinstance(obj, (PatchEmbeddings, ConvX)): obj.optimize(half)
    for obj in objects:
      if isinstance(obj, Linear): obj.optimize(half)
    if self.cfg.segmentation_head: self.segmentation_head.optimize(half)
    self._optimized, self._half = True, half
    self._cpu_np_cache = {}
    self._cpu_packed_cache = {}
    self._cpu_ctx = None

  @staticmethod
  def load_weights(model:"RFDETR", weights_path:str|None=None, fp16:bool|None=None) -> list[Tensor]:
    if weights_path is None: weights_path = fetch(model.cfg.weight_url)
    if fp16 is None:
      from tinygrad import Device
      try:
        arch = getattr(Device[Device.DEFAULT], "arch", "")
        fp16 = Device.DEFAULT.split(":")[0] == "CUDA" and int(arch[3:]) >= 75
      except Exception: fp16 = False
    ret = load_state_dict(model, safe_load(weights_path), strict=True, verbose=False)
    model.optimize(half=fp16)
    return ret

def _upsample_masks_bilinear(masks:np.ndarray, out_h:int, out_w:int) -> np.ndarray:
  """(K,Hm,Wm) float32 mask logits -> (K,out_h,out_w) bool, matching torch F.interpolate(bilinear, align_corners=False)>0."""
  K, H, W = masks.shape
  if K == 0: return np.zeros((0, out_h, out_w), dtype=bool)
  ys = (np.arange(out_h, dtype=np.float32) + 0.5) * (H / out_h) - 0.5
  xs = (np.arange(out_w, dtype=np.float32) + 0.5) * (W / out_w) - 0.5
  ys = np.maximum(ys, 0.0); xs = np.maximum(xs, 0.0)
  y0 = np.minimum(np.floor(ys).astype(np.int64), H - 1); x0 = np.minimum(np.floor(xs).astype(np.int64), W - 1)
  y1 = np.minimum(y0 + 1, H - 1); x1 = np.minimum(x0 + 1, W - 1)
  wy = (ys - y0).astype(np.float32); wx = (xs - x0).astype(np.float32)
  wy0 = (1.0 - wy)[None, :, None]; wy1 = wy[None, :, None]
  wx0 = (1.0 - wx)[None, None, :]; wx1 = wx[None, None, :]
  out = np.empty((K, out_h, out_w), dtype=bool)
  for k0 in range(0, K, 16):
    v = masks[k0:k0 + 16]
    vx = v[:, :, x0] * wx0 + v[:, :, x1] * wx1
    out[k0:k0 + 16] = (vx[:, y0, :] * wy0 + vx[:, y1, :] * wy1) > 0.0
  return out

def postprocess(outputs:dict[str, Tensor], image_size:tuple[int, int] = (384, 384), num_select:int = 300,
                threshold:float|None = None) -> dict[str, np.ndarray]:
  """Decode raw outputs into top-k detections in pixel xyxy boxes.

  Returns dict with scores, labels, boxes (N,4 xyxy), query_indices, sorted by score descending.
  For segmentation outputs (``pred_masks`` present) also returns ``masks``: (N,H,W) bool masks
  upsampled bilinearly to the model input resolution and thresholded at logit > 0.
  """
  H, W = image_size
  logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]
  logits_np = logits.numpy() if isinstance(logits, Tensor) else np.asarray(logits)
  boxes_np = boxes.numpy() if isinstance(boxes, Tensor) else np.asarray(boxes)
  masks_raw = outputs.get("pred_masks")
  masks_np = (masks_raw.numpy() if isinstance(masks_raw, Tensor) else np.asarray(masks_raw)) if masks_raw is not None else None
  res = []
  for b in range(logits_np.shape[0]):
    logit_b = logits_np[b].astype(np.float32)                       # (Q,C)
    box_b = boxes_np[b].astype(np.float32)                         # (Q,4)
    prob = 1.0 / (1.0 + np.exp(-logit_b))
    flat = prob.reshape(-1)
    n_select = flat.size if num_select is None else min(num_select, flat.size)
    Q = logit_b.shape[1]
    if n_select < flat.size:
      # exact top-n_select with stable descending order (ties keep lower flat index): bucket on the
      # high bits of the non-negative IEEE754 probabilities to find the cutoff, then select/sort only
      # the boundary bucket instead of sorting all Q*C scores
      buckets = (flat.view(np.uint32) >> 20).astype(np.int32)
      counts = np.bincount(buckets, minlength=4096)
      cum = np.cumsum(counts[::-1])
      thr_bucket = 4095 - int(np.searchsorted(cum, n_select, side="left"))
      above = np.flatnonzero(buckets > thr_bucket)
      eq = np.flatnonzero(buckets == thr_bucket)
      need = n_select - above.size
      if eq.size > need:
        vals = flat[eq]
        thr = np.partition(vals, vals.size - need)[vals.size - need]
        a2 = np.flatnonzero(vals > thr)
        e2 = np.flatnonzero(vals == thr)[:need - a2.size]
        sel = np.concatenate((a2, e2)) if e2.size else a2
        eq = eq[sel]
      part = np.concatenate((above, eq)) if above.size else eq
      order = part[np.lexsort((part, -flat[part]))]
    else:
      order = np.argsort(-flat, kind="stable")
    s = flat[order]
    qi = order // Q
    l = order % Q
    bx = box_b[qi]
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
  return res[0] if len(res) == 1 else res

class RFDETRGraph:
  """CUDA-graph captured RF-DETR inference helper (CUDA + fp16 Tensor Core path).

  Captures a full forward pass once and replays it as a single CUDA graph launch, removing per-kernel
  host launch gaps. The input buffer is fixed; pass a numpy float32 array to upload new input data.
  Returns numpy logits/boxes (reusing internal buffers unless copy=True); postprocess() accepts them.
  """
  def __init__(self, model:RFDETR, input_shape:tuple[int, ...]|None = None, warmup:int = 20):
    from tinygrad import Device, TinyJit
    from tinygrad.runtime.autogen import cuda
    from tinygrad.runtime.ops_cuda import check
    if Device.DEFAULT.split(":")[0] != "CUDA": raise RuntimeError("RFDETRGraph requires the CUDA device")
    self._cuda, self._check = cuda, check
    self._model = model
    cfg = model.cfg
    if input_shape is None: input_shape = (1, 3, cfg.resolution, cfg.resolution)
    self._input_shape = tuple(input_shape)
    self._input = Tensor.zeros(*self._input_shape, dtype=dtypes.float32, device="CUDA").realize()

    if cfg.segmentation_head:
      @TinyJit
      def run(inp:Tensor):
        out = model(inp)
        logits = out["pred_logits"].contiguous()
        boxes = out["pred_boxes"].contiguous()
        masks = out["pred_masks"].contiguous()
        Tensor.realize(logits, boxes, masks)
        return logits, boxes, masks
    else:
      @TinyJit
      def run(inp:Tensor):
        out = model(inp)
        logits = out["pred_logits"].contiguous()
        boxes = out["pred_boxes"].contiguous()
        Tensor.realize(logits, boxes)
        return logits, boxes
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
    # keep the output tensors/models alive: the captured graph writes into their fixed buffers
    logits_t, boxes_t = captured[0], captured[1]
    self._logits_t, self._boxes_t = logits_t, boxes_t
    self._logits_np = np.empty(logits_t.shape, dtype=np.float32)
    self._boxes_np = np.empty(boxes_t.shape, dtype=np.float32)
    self._logits_buf, self._boxes_buf = logits_t.uop.buffer, boxes_t.uop.buffer
    self._logits_ptr, self._logits_bytes = int(self._logits_buf.get_buf("CUDA")), self._logits_buf.nbytes
    self._boxes_ptr, self._boxes_bytes = int(self._boxes_buf.get_buf("CUDA")), self._boxes_buf.nbytes
    self._masks_t = captured[2] if cfg.segmentation_head else None
    if self._masks_t is not None:
      self._masks_np = np.empty(self._masks_t.shape, dtype=np.float32)
      self._masks_buf = self._masks_t.uop.buffer
      self._masks_ptr, self._masks_bytes = int(self._masks_buf.get_buf("CUDA")), self._masks_buf.nbytes
      assert self._masks_bytes == self._masks_np.nbytes
    in_buf = self._input.uop.buffer
    self._input_ptr, self._input_bytes = int(in_buf.get_buf("CUDA")), in_buf.nbytes
    assert self._logits_bytes == self._logits_np.nbytes and self._boxes_bytes == self._boxes_np.nbytes
    assert self._input_bytes == int(np.prod(self._input_shape)) * 4

  def __call__(self, input_np:np.ndarray|None = None, copy:bool = False):
    cuda, check = self._cuda, self._check
    if input_np is not None:
      arr = np.ascontiguousarray(input_np, dtype=np.float32)
      if arr.shape != self._input_shape:
        raise ValueError(f"input shape {arr.shape} does not match captured input shape {self._input_shape}")
      check(cuda.cuMemcpyHtoDAsync_v2(self._input_ptr, arr.ctypes.data, self._input_bytes, self._stream))
    check(cuda.cuGraphLaunch(self._graph_exec, self._stream))
    check(cuda.cuStreamSynchronize(self._stream))
    check(cuda.cuMemcpyDtoH_v2(self._logits_np.ctypes.data, self._logits_ptr, self._logits_bytes))
    check(cuda.cuMemcpyDtoH_v2(self._boxes_np.ctypes.data, self._boxes_ptr, self._boxes_bytes))
    if self._masks_t is not None:
      check(cuda.cuMemcpyDtoH_v2(self._masks_np.ctypes.data, self._masks_ptr, self._masks_bytes))
      if copy: return self._logits_np.copy(), self._boxes_np.copy(), self._masks_np.copy()
      return self._logits_np, self._boxes_np, self._masks_np
    if copy: return self._logits_np.copy(), self._boxes_np.copy()
    return self._logits_np, self._boxes_np

__all__ = [
  "RFDETR", "RFDETRConfig", "NANO_CONFIG", "SMALL_CONFIG", "MEDIUM_CONFIG", "LARGE_CONFIG",
  "SEG_NANO_CONFIG", "SEG_SMALL_CONFIG", "SEG_MEDIUM_CONFIG", "SEG_LARGE_CONFIG", "SEG_XLARGE_CONFIG", "SEG_2XLARGE_CONFIG",
  "CONFIGS", "MODEL_URLS", "bilinear_grid_sample", "position_embedding_sine", "gen_sineembed_for_position", "postprocess", "RFDETRGraph",
]
