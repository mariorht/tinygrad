"""Custom fp16->fp32 UOp CUDA kernels for NHWC LibreYOLO26 inference (Turing sm_75+).

All kernels operate natively on NHWC fp16 feature maps with fp32 accumulation and fused
bias / activation / residual epilogues, eliminating im2col materialization, NCHW<->NHWC
layout transposes, and multi-kernel Winograd overhead on depthwise/dense convolutions.
"""
from __future__ import annotations

import functools, weakref
from typing import Optional

from tinygrad import Tensor, UOp, dtypes, Device
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import AxisType, KernelInfo


def nhwc_fp16_supported(x:Tensor) -> bool:
  dev = x.device
  if x.dtype != dtypes.float16 or not isinstance(dev, str) or dev.split(":")[0] != "CUDA": return False
  arch = Device[dev].renderer.target.arch
  return arch.startswith("sm_") and int(arch[3:]) >= 75


# ---------------------------------------------------------------------------
# Packed weight cache (keyed by weight Tensor id + weakref, realized once)
# ---------------------------------------------------------------------------
_WEIGHT_CACHE: dict[tuple[int, str], tuple[weakref.ref, Tensor]] = {}


def pack_weight(w:Tensor, kind:str) -> Tensor:
  key = (id(w), kind)
  ent = _WEIGHT_CACHE.get(key)
  if ent is not None and ent[0]() is w:
    return ent[1]
  if kind == "1x1":
    # (CO, CI, 1, 1) -> (CO, CI)
    wp = w.reshape(w.shape[0], w.shape[1]).contiguous().realize()
  elif kind == "kxk":
    # (CO, CI, KH, KW) -> (CO, KH, KW, CI)
    wp = w.permute(0, 2, 3, 1).contiguous().realize()
  elif kind == "dw":
    # (C, 1, KH, KW) -> (KH, KW, C)
    wp = w.reshape(w.shape[0], w.shape[2], w.shape[3]).permute(1, 2, 0).contiguous().realize()
  else:
    raise ValueError(kind)
  _WEIGHT_CACHE[key] = (weakref.ref(w), wp)
  return wp


def _apply_act(val:UOp, act:Optional[str]) -> UOp:
  if act == "relu":
    return val.maximum(UOp.const(0.0, dtypes.float))
  if act == "silu":
    return val * (UOp.const(1.0, dtypes.float) + (val * UOp.const(-1.0, dtypes.float)).exp()).reciprocal()
  return val


# ---------------------------------------------------------------------------
# 1. Stem1: NCHW (1, 3, H, W) fp16 -> NHWC (1, H//2, W//2, CO) fp16
#    Direct 3x3 stride-2 pad-1 conv, no input transpose needed.
# ---------------------------------------------------------------------------
@functools.cache
def _stem1_kernel(IH:int, IW:int, CO:int, act:Optional[str]) -> callable:
  OH, OW = IH // 2, IW // 2
  VEC = 4 if CO % 4 == 0 else (2 if CO % 2 == 0 else 1)
  CV = CO // VEC
  TOTAL = OH * OW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  kname = f"ly_stem1_{IH}x{IW}_{CO}_{act or 'none'}"

  def kernel(Y:UOp, X:UOp, W:UOp, bias:UOp) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    cv = idx_v % CV
    pix = idx_v // CV
    oh = pix // OW
    ow = pix % OW
    c0 = cv * VEC

    Xf = X.reshape(3 * IH * IW)
    # W is packed as (KH, KW, 3, CO) or (CO, 3, KH, KW) -> let's use (CO, 27) or (27, CO)!
    # Using W packed as (9, 3, CO) = (27, CO) makes W loads 100% coalesced across CO!
    Wf = W.reshape(27 * CO)
    Bf = bias.reshape(CO)
    Yf = Y.reshape(OH * OW * CO)

    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    c = c0 + u
    acc = Bf.index(c.valid(valid_t) if valid_t is not None else c).load().cast(dtypes.float)

    for r in range(3):
      ih = oh * 2 - 1 + r
      in_h = (ih >= 0) & (ih < IH)
      for s in range(3):
        iw = ow * 2 - 1 + s
        in_hw = in_h & (iw >= 0) & (iw < IW)
        if valid_t is not None: in_hw = in_hw & valid_t
        hw_off = ih * IW + iw
        for ic in range(3):
          xv = Xf.index((ic * (IH * IW) + hw_off).valid(in_hw)).load().cast(dtypes.float)
          widx = ((r * 3 + s) * 3 + ic) * CO + c
          wv = Wf.index(widx.valid(valid_t) if valid_t is not None else widx).load().cast(dtypes.float)
          acc = acc + xv * wv

    acc = _apply_act(acc, act)
    yidx = (oh * OW + ow) * CO + c
    st = Yf.index(yidx.valid(valid_t) if valid_t is not None else yidx).store(acc.cast(dtypes.half))
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_stem1(x_nchw:Tensor, w_oihw:Tensor, bias:Tensor, act:Optional[str]="relu") -> Tensor:
  _, ic, ih, iw = x_nchw.shape
  co = w_oihw.shape[0]
  assert ic == 3 and w_oihw.shape[2:] == (3, 3)
  key = (id(w_oihw), "stem1")
  ent = _WEIGHT_CACHE.get(key)
  if ent is not None and ent[0]() is w_oihw:
    wp = ent[1]
  else:
    # (CO, 3, 3, 3) -> (3, 3, 3, CO) = (KH, KW, IC, CO)
    wp = w_oihw.permute(2, 3, 1, 0).contiguous().realize()
    _WEIGHT_CACHE[key] = (weakref.ref(w_oihw), wp)
  out = Tensor.empty(1, ih // 2, iw // 2, co, dtype=dtypes.half, device=x_nchw.device)
  return Tensor.custom_kernel(out, x_nchw, wp, bias, fxn=_stem1_kernel(ih, iw, co, act))[0]


# ---------------------------------------------------------------------------
# 2. Split-K reduction helper (for both 1x1 and kxk WMMA kernels)
# ---------------------------------------------------------------------------
@functools.cache
def _splitk_reduce_kernel(M:int, N:int, S:int, has_bias:bool, act:Optional[str], has_res:bool, out_nchw_f32:bool) -> callable:
  MN = M * N
  VEC = 4 if (not out_nchw_f32 and MN % 4 == 0 and N % 4 == 0) else 1
  THREADS = 128
  BLOCKS = (MN // VEC + THREADS - 1) // THREADS
  kname = f"ly_skred_{M}_{N}_{S}_b{int(has_bias)}_{act or 'none'}_r{int(has_res)}_t{int(out_nchw_f32)}"

  def kernel(out:UOp, part:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    pf = part.reshape(S * MN)
    of = out.reshape(MN)
    bf = bias.reshape(N) if has_bias else None
    rf = res.reshape(MN) if has_res else None
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    idx = (blk * THREADS + tid) * VEC + u
    valid = idx < MN if (MN // VEC) % THREADS != 0 else None
    acc = UOp.const(0.0, dtypes.float)
    for s in range(S):
      pidx = s * MN + idx
      acc = acc + pf.index(pidx.valid(valid) if valid is not None else pidx).load()
    if has_bias:
      n_i = idx % N
      acc = acc + bf.index(n_i.valid(valid) if valid is not None else n_i).load().cast(dtypes.float)
    acc = _apply_act(acc, act)
    if has_res:
      acc = acc + rf.index(idx.valid(valid) if valid is not None else idx).load().cast(dtypes.float)
    if out_nchw_f32:
      m_i = idx // N
      n_i = idx % N
      oidx = n_i * M + m_i
      st = of.index(oidx.valid(valid) if valid is not None else oidx).store(acc)
    else:
      st = of.index(idx.valid(valid) if valid is not None else idx).store(acc.cast(dtypes.half))
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


# ---------------------------------------------------------------------------
# 3. 1x1 Conv (NHWC fp16->fp32 WMMA GEMM + fused bias/act/residual)
#    Also includes fast SIMT dot-product path for tiny N <= 8 (box=4, iou=1)
# ---------------------------------------------------------------------------
@functools.cache
def _conv1x1_small_n_kernel(M:int, N:int, K:int, has_bias:bool, act:Optional[str], has_res:bool, out_f32:bool) -> callable:
  # Each thread computes 1 output pixel (all N <= 8 channels) with K vectorized by 4!
  VEC_K = 4 if K % 4 == 0 else 1
  THREADS = 128
  BLOCKS = (M + THREADS - 1) // THREADS
  kname = f"ly_c1x1_sn_{M}_{N}_{K}_b{int(has_bias)}_{act or 'none'}_f{int(out_f32)}"

  def kernel(C:UOp, A:UOp, B:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    m = blk * THREADS + tid
    valid_m = m < M if M % THREADS != 0 else None

    Af = A.reshape(M * K)
    Bf = B.reshape(N * K)
    Cf = C.reshape(M * N)
    bf = bias.reshape(N) if has_bias else None
    rf = res.reshape(M * N) if has_res else None

    acc = UOp.placeholder((N,), dtypes.float, slot=0, addrspace=AddrSpace.REG)
    if has_bias:
      init = UOp.group(*[acc[n].store(bf.index(n).load().cast(dtypes.float)) for n in range(N)])
    else:
      init = acc.store(acc.zeros_like(buffer=False))
    acc = acc.after(init)

    kt = UOp.range(K // VEC_K, 10)
    a_vals = []
    for v in range(VEC_K):
      aidx = m * K + kt * VEC_K + v
      a_vals.append(Af.index(aidx.valid(valid_m) if valid_m is not None else aidx).load().cast(dtypes.float))
    upd = []
    for n in range(N):
      cur = acc.after(kt)[n]
      for v in range(VEC_K):
        bv = Bf.index(n * K + kt * VEC_K + v).load().cast(dtypes.float)
        cur = cur + a_vals[v] * bv
      upd.append(acc[n].store(cur))
    acc_f = acc.after(UOp.group(*upd).end(kt))

    out_dt = dtypes.float if out_f32 else dtypes.half
    stores = []
    for n in range(N):
      val = _apply_act(acc_f[n], act)
      if has_res:
        ridx = m * N + n
        val = val + rf.index(ridx.valid(valid_m) if valid_m is not None else ridx).load().cast(dtypes.float)
      cidx = m * N + n
      stores.append(Cf.index(cidx.valid(valid_m) if valid_m is not None else cidx).store(val.cast(out_dt)))
    return UOp.group(*stores).end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def _plan_1x1(M:int, N:int, K:int) -> tuple[int, int, int, int, int, int]:
  """Select (BM, BN, BK, WM, WN, split_k) for 1x1 WMMA on Turing sm_75 (30 SMs)."""
  if N <= 32:
    BM, BN, WM, WN = (64, 32, 2, 2) if M >= 1600 else (32, 32, 2, 2)
  elif M <= 400:
    BM = 64 if M >= 200 else 32
    BN = 64
    WM, WN = 2, 2
  elif M <= 1600:
    BM, BN, WM, WN = (64, 128, 2, 2) if N >= 256 else (64, 64, 2, 2)
  else:
    BM, BN, WM, WN = 64, 64, 2, 2

  if K >= 256 and K % 64 == 0 and BM == 64 and BN == 64:
    BK = 64
  elif K >= 32 and (K % 32 == 0 or K >= 48):
    BK = 32
  elif K >= 16:
    BK = 16
  else:
    BK = 8

  gm = (M + BM - 1) // BM
  gn = (N + BN - 1) // BN
  blocks = gm * gn
  KT = (K + BK - 1) // BK
  S = 1
  if blocks < 30 and KT >= 8:
    for cand in (4, 2):
      if KT >= cand * 4 and blocks * cand <= 120:
        S = cand
        break
  return BM, BN, BK, WM, WN, S


@functools.cache
def _wmma_1x1_kernel(M:int, N:int, K:int, BM:int, BN:int, BK:int, WM:int, WN:int, S:int,
                     has_bias:bool, act:Optional[str], has_res:bool, out_nchw_f32:bool) -> callable:
  THREADS = WM * WN * 32
  WARP_M = BM // WM
  WARP_N = BN // WN
  assert WARP_M % 16 == 0 and WARP_N % 8 == 0 and BK % 8 == 0
  RM, RN, KS = WARP_M // 16, WARP_N // 8, BK // 8
  VEC = 4 if (BK % 4 == 0 and K % 4 == 0 and (BM * BK) % (THREADS * 4) == 0 and (BN * BK) % (THREADS * 4) == 0) else (
        2 if (BK % 2 == 0 and K % 2 == 0 and (BM * BK) % (THREADS * 2) == 0 and (BN * BK) % (THREADS * 2) == 0) else 1)
  KT = (K + BK - 1) // BK
  TILES_PER = (KT + S - 1) // S if S > 1 else KT
  pad_s = 8
  kname = f"ly_1x1_{M}_{N}_{K}_{BM}x{BN}x{BK}_sk{S}_b{int(has_bias)}_{act or 'none'}_r{int(has_res)}_t{int(out_nchw_f32)}"

  def kernel(C:UOp, A:UOp, B:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    bm = UOp.range((M + BM - 1) // BM, 0, AxisType.GLOBAL)
    bn = UOp.range((N + BN - 1) // BN, 1, AxisType.GLOBAL)
    ks_blk = UOp.range(S, 2, AxisType.GLOBAL) if S > 1 else None
    wm = UOp.range(WM, 3, AxisType.LOCAL)
    wn = UOp.range(WN, 4, AxisType.LOCAL)
    lane = UOp.range(32, -1, AxisType.WARP)
    tid = (wm * WN + wn) * 32 + lane

    Af = A.reshape(M * K)
    Bf = B.reshape(N * K)
    stride = BK + pad_s
    As = UOp.placeholder((BM * stride,), dtypes.half, slot=0, addrspace=AddrSpace.LOCAL)
    Bs = UOp.placeholder((BN * stride,), dtypes.half, slot=1, addrspace=AddrSpace.LOCAL)

    acc = UOp.placeholder((RM, RN, 4), dtypes.float, slot=2, addrspace=AddrSpace.REG)
    acc = acc.after(acc.store(acc.zeros_like(buffer=False)))

    g = lane // 4
    t = lane % 4

    kt = UOp.range(TILES_PER, 100)
    kt_idx = (ks_blk * TILES_PER + kt) if S > 1 else kt
    cpr = BK // VEC
    na = (BM * BK) // (THREADS * VEC)
    nb = (BN * BK) // (THREADS * VEC)
    need_ma = (M % BM != 0) or (K % BK != 0) or (S > 1 and KT % S != 0)
    need_nb = (N % BN != 0) or (K % BK != 0) or (S > 1 and KT % S != 0)

    a_st, b_st = [], []
    for s in range(na):
      l = s * THREADS + tid
      mi = l // cpr
      kc = (l % cpr) * VEC
      mg = bm * BM + mi
      kg = kt_idx * BK + kc
      if VEC > 1:
        u = UOp.range(VEC, 200 + s, AxisType.UPCAST)
        idx = mg * K + kg + u
        val = Af.index(idx.valid((mg < M) & (kg < K)) if need_ma else idx).load()
        a_st.append(As.index(mi * stride + kc + u).store(val).end(u))
      else:
        idx = mg * K + kg
        val = Af.index(idx.valid((mg < M) & (kg < K)) if need_ma else idx).load()
        a_st.append(As.index(mi * stride + kc).store(val))
    for s in range(nb):
      l = s * THREADS + tid
      ni = l // cpr
      kc = (l % cpr) * VEC
      ng = bn * BN + ni
      kg = kt_idx * BK + kc
      if VEC > 1:
        u = UOp.range(VEC, 300 + s, AxisType.UPCAST)
        idx = ng * K + kg + u
        val = Bf.index(idx.valid((ng < N) & (kg < K)) if need_nb else idx).load()
        b_st.append(Bs.index(ni * stride + kc + u).store(val).end(u))
      else:
        idx = ng * K + kg
        val = Bf.index(idx.valid((ng < N) & (kg < K)) if need_nb else idx).load()
        b_st.append(Bs.index(ni * stride + kc).store(val))

    bar = UOp.barrier(UOp.group(*a_st), UOp.group(*b_st))
    As_r = As.after(bar)
    Bs_r = Bs.after(bar)

    cur_m = [[UOp.stack(*[acc.after(kt)[rm, rn, e] for e in range(4)]) for rn in range(RN)] for rm in range(RM)]
    for ks_i in range(KS):
      k0 = ks_i * 8 + t * 2
      Ar = []
      for rm in range(RM):
        r0 = (wm * WARP_M + rm * 16 + g) * stride + k0
        r1 = r0 + 8 * stride
        Ar.append(UOp.stack(As_r.index(r0).load(), As_r.index(r0 + 1).load(),
                            As_r.index(r1).load(), As_r.index(r1 + 1).load()))
      Br = []
      for rn in range(RN):
        c0 = (wn * WARP_N + rn * 8 + g) * stride + k0
        Br.append(UOp.stack(Bs_r.index(c0).load(), Bs_r.index(c0 + 1).load()))
      for rm in range(RM):
        for rn in range(RN):
          cur_m[rm][rn] = UOp.wmma(Ar[rm], Br[rn], cur_m[rm][rn], (8, 16, 8), 32)
    acc_st = []
    for rm in range(RM):
      for rn in range(RN):
        for e in range(4):
          acc_st.append(acc[rm, rn, e].store(cur_m[rm][rn].index(e)))
    acc_final = acc.after(UOp.group(*acc_st).barrier().end(kt))

    out_dt = dtypes.float if (S > 1 or out_nchw_f32) else dtypes.half
    Cf = C.reshape(S * M * N) if S > 1 else C.reshape(M * N)
    c_off = ks_blk * (M * N) if S > 1 else 0
    bf = bias.reshape(N) if (has_bias and S == 1) else None
    rf = res.reshape(M * N) if (has_res and S == 1) else None

    c_stores = []
    for rm in range(RM):
      mg0 = bm * BM + wm * WARP_M + rm * 16 + g
      mg1 = mg0 + 8
      for rn in range(RN):
        ng0 = bn * BN + wn * WARP_N + rn * 8 + t * 2
        for row_i, mg in enumerate([mg0, mg1]):
          vals = []
          for j in range(2):
            val = acc_final[rm, rn, row_i * 2 + j]
            if S == 1:
              ng = ng0 + j
              if has_bias:
                val = val + bf.index(ng.valid(ng < N) if N % BN != 0 else ng).load().cast(dtypes.float)
              val = _apply_act(val, act)
              if has_res:
                ridx = mg * N + ng
                val = val + rf.index(ridx.valid((mg < M) & (ng < N)) if (M % BM != 0 or N % BN != 0) else ridx).load().cast(dtypes.float)
            vals.append(val.cast(out_dt))
          if out_nchw_f32 and S == 1:
            for j in range(2):
              ng = ng0 + j
              oidx = ng * M + mg
              valid = (mg < M) & (ng < N) if (M % BM != 0 or N % BN != 0) else None
              c_stores.append(Cf.index(oidx.valid(valid) if valid is not None else oidx).store(vals[j]))
          elif N % 2 == 0:
            idx = c_off + mg * N + ng0
            u = UOp.range(2, 700 + rm * 64 + rn * 4 + row_i, AxisType.UPCAST)
            v = (u < 1).where(vals[0], vals[1])
            valid = (mg < M) & (ng0 < N) if (M % BM != 0 or N % BN != 0) else None
            c_stores.append(Cf.index((idx + u).valid(valid) if valid is not None else (idx + u)).store(v).end(u))
          else:
            for j in range(2):
              ng = ng0 + j
              c_stores.append(Cf.index((c_off + mg * N + ng).valid((mg < M) & (ng < N))).store(vals[j]))

    if S > 1:
      sink = UOp.group(*c_stores).end(wm, wn, lane).end(ks_blk, bn, bm)
    else:
      sink = UOp.group(*c_stores).end(wm, wn, lane).end(bm, bn)
    return sink.sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_conv1x1(x:Tensor, w_oihw:Tensor, bias:Optional[Tensor]=None, act:Optional[str]=None,
                 res:Optional[Tensor]=None, out_nchw_f32:bool=False) -> Tensor:
  _, H, W, CI = x.shape
  CO = w_oihw.shape[0]
  M, N, K = H * W, CO, CI
  wp = pack_weight(w_oihw, "1x1")
  has_bias = bias is not None
  has_res = res is not None

  # Fast SIMT path for tiny CO <= 8 (e.g., box pred CO=4, mask_iou pred CO=1)
  if N <= 8 and not out_nchw_f32:
    out = Tensor.empty(1, H, W, N, dtype=dtypes.half, device=x.device)
    fxn = _conv1x1_small_n_kernel(M, N, K, has_bias, act, has_res, False)
    args = [out, x, wp]
    if has_bias: args.append(bias)
    if has_res: args.append(res)
    return Tensor.custom_kernel(*args, fxn=fxn)[0]

  BM, BN, BK, WM, WN, S = _plan_1x1(M, N, K)
  if S == 1:
    out = Tensor.empty(1, N, H, W, dtype=dtypes.float, device=x.device) if out_nchw_f32 else Tensor.empty(1, H, W, N, dtype=dtypes.half, device=x.device)
    fxn = _wmma_1x1_kernel(M, N, K, BM, BN, BK, WM, WN, 1, has_bias, act, has_res, out_nchw_f32)
    args = [out, x, wp]
    if has_bias: args.append(bias)
    if has_res: args.append(res)
    return Tensor.custom_kernel(*args, fxn=fxn)[0]
  else:
    part = Tensor.empty(S, M, N, dtype=dtypes.float, device=x.device)
    fxn = _wmma_1x1_kernel(M, N, K, BM, BN, BK, WM, WN, S, False, None, False, False)
    p = Tensor.custom_kernel(part, x, wp, fxn=fxn)[0]
    out = Tensor.empty(1, N, H, W, dtype=dtypes.float, device=x.device) if out_nchw_f32 else Tensor.empty(1, H, W, N, dtype=dtypes.half, device=x.device)
    red = _splitk_reduce_kernel(M, N, S, has_bias, act, has_res, out_nchw_f32)
    rargs = [out, p]
    if has_bias: rargs.append(bias)
    if has_res: rargs.append(res)
    return Tensor.custom_kernel(*rargs, fxn=red)[0]


# ---------------------------------------------------------------------------
# 4. General k x k Dense Conv (NHWC fp16->fp32 Implicit GEMM WMMA)
# ---------------------------------------------------------------------------
def _plan_kxk(OH:int, OW:int, CI:int, CO:int, KH:int, KW:int) -> tuple[int, int, int, int, int, int]:
  M, N = OH * OW, CO
  if N <= 32:
    BM, BN, WM, WN = (64, 32, 2, 2) if M >= 1600 else (32, 32, 2, 2)
  elif M >= 6400 and N <= 128:
    BM, BN, WM, WN = 128, 64, 2, 2
  else:
    BM, BN, WM, WN = 64, 64, 2, 2

  if CI % 64 == 0 and CI >= 128 and BM == 64 and BN == 64:
    BK = 64
  elif CI >= 24 and (CI % 32 == 0 or CI >= 96):
    BK = 32
  elif CI >= 16 or CI == 12:
    BK = 16
  else:
    BK = 8

  RS = KH * KW
  CT = (CI + BK - 1) // BK
  KT = RS * CT
  gm = (M + BM - 1) // BM
  gn = (N + BN - 1) // BN
  blocks = gm * gn
  S = 1
  if blocks < 30 and KT >= 9:
    for cand in (4, 2):
      if KT >= cand * 3 and blocks * cand <= 120:
        S = cand
        break
  return BM, BN, BK, WM, WN, S


@functools.cache
def _wmma_kxk_kernel(IH:int, IW:int, CI:int, CO:int, KH:int, KW:int, SH:int, SW:int,
                     PT:int, PL:int, PB:int, PR:int,
                     BM:int, BN:int, BK:int, WM:int, WN:int, S:int,
                     has_bias:bool, act:Optional[str], has_res:bool) -> callable:
  OH = (IH + PT + PB - KH) // SH + 1
  OW = (IW + PL + PR - KW) // SW + 1
  M, N, RS = OH * OW, CO, KH * KW
  CT = (CI + BK - 1) // BK
  KT = RS * CT
  TILES_PER = (KT + S - 1) // S if S > 1 else KT

  THREADS = WM * WN * 32
  WARP_M = BM // WM
  WARP_N = BN // WN
  assert WARP_M % 16 == 0 and WARP_N % 8 == 0 and BK % 8 == 0
  RM, RN, KS = WARP_M // 16, WARP_N // 8, BK // 8
  VEC = 4 if (BK % 4 == 0 and CI % 4 == 0 and (BM * BK) % (THREADS * 4) == 0 and (BN * BK) % (THREADS * 4) == 0) else (
        2 if (BK % 2 == 0 and CI % 2 == 0 and (BM * BK) % (THREADS * 2) == 0 and (BN * BK) % (THREADS * 2) == 0) else 1)
  pad_s = 8
  kname = f"ly_kxk_{IH}x{IW}_{CI}_{CO}_{KH}x{KW}_s{SH}_{BM}x{BN}x{BK}_sk{S}_b{int(has_bias)}_{act or 'none'}_r{int(has_res)}"

  def kernel(Y:UOp, X:UOp, W:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    bm = UOp.range((M + BM - 1) // BM, 0, AxisType.GLOBAL)
    bn = UOp.range((N + BN - 1) // BN, 1, AxisType.GLOBAL)
    ks_blk = UOp.range(S, 2, AxisType.GLOBAL) if S > 1 else None
    wm = UOp.range(WM, 3, AxisType.LOCAL)
    wn = UOp.range(WN, 4, AxisType.LOCAL)
    lane = UOp.range(32, -1, AxisType.WARP)
    tid = (wm * WN + wn) * 32 + lane

    Xf = X.reshape(IH * IW * CI)
    Wf = W.reshape(CO * RS * CI)
    stride = BK + pad_s
    As = UOp.placeholder((BM * stride,), dtypes.half, slot=0, addrspace=AddrSpace.LOCAL)
    Bs = UOp.placeholder((BN * stride,), dtypes.half, slot=1, addrspace=AddrSpace.LOCAL)

    acc = UOp.placeholder((RM, RN, 4), dtypes.float, slot=2, addrspace=AddrSpace.REG)
    acc = acc.after(acc.store(acc.zeros_like(buffer=False)))

    cpr = BK // VEC
    na = (BM * BK) // (THREADS * VEC)
    nb = (BN * BK) // (THREADS * VEC)
    a_meta = []
    for s in range(na):
      l = s * THREADS + tid
      mi = l // cpr
      kc_in = (l % cpr) * VEC
      mg = bm * BM + mi
      oh = mg // OW
      ow = mg % OW
      a_meta.append((mi, kc_in, mg, oh, ow))
    b_meta = []
    for s in range(nb):
      l = s * THREADS + tid
      ni = l // cpr
      kc_in = (l % cpr) * VEC
      ng = bn * BN + ni
      b_meta.append((ni, kc_in, ng))

    g = lane // 4
    t = lane % 4

    kt = UOp.range(TILES_PER, 100)
    kt_g = (ks_blk * TILES_PER + kt) if S > 1 else kt
    rs_idx = kt_g // CT if CT > 1 else kt_g
    ct_idx = kt_g % CT if CT > 1 else UOp.const(0, dtypes.int32)
    r_idx = rs_idx // KW if KW > 1 else rs_idx
    s_idx = rs_idx % KW if KW > 1 else UOp.const(0, dtypes.int32)
    in_kt = (kt_g < KT) if (S > 1 and KT % S != 0) else None

    a_st, b_st = [], []
    for idx_s, (mi, kc_in, mg, oh, ow) in enumerate(a_meta):
      ih = oh * SH - PT + r_idx
      iw = ow * SW - PL + s_idx
      kc = ct_idx * BK + kc_in
      valid = (ih >= 0) & (ih < IH) & (iw >= 0) & (iw < IW)
      if M % BM != 0: valid = valid & (mg < M)
      if CI % BK != 0: valid = valid & (kc < CI)
      if in_kt is not None: valid = valid & in_kt
      base_x = (ih * IW + iw) * CI + kc
      if VEC > 1:
        u = UOp.range(VEC, 200 + idx_s, AxisType.UPCAST)
        val = Xf.index((base_x + u).valid(valid)).load()
        a_st.append(As.index(mi * stride + kc_in + u).store(val).end(u))
      else:
        val = Xf.index(base_x.valid(valid)).load()
        a_st.append(As.index(mi * stride + kc_in).store(val))

    for idx_s, (ni, kc_in, ng) in enumerate(b_meta):
      kc = ct_idx * BK + kc_in
      valid = UOp.const(True, dtypes.bool)
      need_v = False
      if N % BN != 0: valid = valid & (ng < N); need_v = True
      if CI % BK != 0: valid = valid & (kc < CI); need_v = True
      if in_kt is not None: valid = valid & in_kt; need_v = True
      base_w = (ng * RS + rs_idx) * CI + kc
      if VEC > 1:
        u = UOp.range(VEC, 300 + idx_s, AxisType.UPCAST)
        idx = (base_w + u).valid(valid) if need_v else (base_w + u)
        val = Wf.index(idx).load()
        b_st.append(Bs.index(ni * stride + kc_in + u).store(val).end(u))
      else:
        idx = base_w.valid(valid) if need_v else base_w
        val = Wf.index(idx).load()
        b_st.append(Bs.index(ni * stride + kc_in).store(val))

    bar = UOp.barrier(UOp.group(*a_st), UOp.group(*b_st))
    As_r = As.after(bar)
    Bs_r = Bs.after(bar)

    cur_m = [[UOp.stack(*[acc.after(kt)[rm, rn, e] for e in range(4)]) for rn in range(RN)] for rm in range(RM)]
    for ks_i in range(KS):
      k0 = ks_i * 8 + t * 2
      Ar = []
      for rm in range(RM):
        r0 = (wm * WARP_M + rm * 16 + g) * stride + k0
        r1 = r0 + 8 * stride
        Ar.append(UOp.stack(As_r.index(r0).load(), As_r.index(r0 + 1).load(),
                            As_r.index(r1).load(), As_r.index(r1 + 1).load()))
      Br = []
      for rn in range(RN):
        c0 = (wn * WARP_N + rn * 8 + g) * stride + k0
        Br.append(UOp.stack(Bs_r.index(c0).load(), Bs_r.index(c0 + 1).load()))
      for rm in range(RM):
        for rn in range(RN):
          cur_m[rm][rn] = UOp.wmma(Ar[rm], Br[rn], cur_m[rm][rn], (8, 16, 8), 32)
    acc_st = []
    for rm in range(RM):
      for rn in range(RN):
        for e in range(4):
          acc_st.append(acc[rm, rn, e].store(cur_m[rm][rn].index(e)))
    acc_final = acc.after(UOp.group(*acc_st).barrier().end(kt))

    out_dt = dtypes.float if S > 1 else dtypes.half
    Yf = Y.reshape(S * M * N) if S > 1 else Y.reshape(M * N)
    y_off = ks_blk * (M * N) if S > 1 else 0
    bf = bias.reshape(N) if (has_bias and S == 1) else None
    rf = res.reshape(M * N) if (has_res and S == 1) else None

    c_stores = []
    for rm in range(RM):
      mg0 = bm * BM + wm * WARP_M + rm * 16 + g
      mg1 = mg0 + 8
      for rn in range(RN):
        ng0 = bn * BN + wn * WARP_N + rn * 8 + t * 2
        for row_i, mg in enumerate([mg0, mg1]):
          vals = []
          for j in range(2):
            val = acc_final[rm, rn, row_i * 2 + j]
            if S == 1:
              ng = ng0 + j
              if has_bias:
                val = val + bf.index(ng.valid(ng < N) if N % BN != 0 else ng).load().cast(dtypes.float)
              val = _apply_act(val, act)
              if has_res:
                ridx = mg * N + ng
                val = val + rf.index(ridx.valid((mg < M) & (ng < N)) if (M % BM != 0 or N % BN != 0) else ridx).load().cast(dtypes.float)
            vals.append(val.cast(out_dt))
          if N % 2 == 0:
            idx = y_off + mg * N + ng0
            u = UOp.range(2, 700 + rm * 64 + rn * 4 + row_i, AxisType.UPCAST)
            v = (u < 1).where(vals[0], vals[1])
            valid = (mg < M) & (ng0 < N) if (M % BM != 0 or N % BN != 0) else None
            c_stores.append(Yf.index((idx + u).valid(valid) if valid is not None else (idx + u)).store(v).end(u))
          else:
            for j in range(2):
              ng = ng0 + j
              c_stores.append(Yf.index((y_off + mg * N + ng).valid((mg < M) & (ng < N))).store(vals[j]))

    if S > 1:
      sink = UOp.group(*c_stores).end(wm, wn, lane).end(ks_blk, bn, bm)
    else:
      sink = UOp.group(*c_stores).end(wm, wn, lane).end(bm, bn)
    return sink.sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_conv_kxk(x:Tensor, w_oihw:Tensor, bias:Optional[Tensor]=None, stride:int|tuple[int,int]=1,
                  padding:int|tuple[int,int,int,int]=1, act:Optional[str]=None, res:Optional[Tensor]=None) -> Tensor:
  _, IH, IW, CI = x.shape
  CO, _, KH, KW = w_oihw.shape
  SH, SW = stride if isinstance(stride, tuple) else (stride, stride)
  if isinstance(padding, int):
    PT = PL = PB = PR = padding
  elif len(padding) == 2:
    PT = PB = padding[0]; PL = PR = padding[1]
  else:
    PT, PL, PB, PR = padding
  OH = (IH + PT + PB - KH) // SH + 1
  OW = (IW + PL + PR - KW) // SW + 1
  wp = pack_weight(w_oihw, "kxk")
  has_bias = bias is not None
  has_res = res is not None
  BM, BN, BK, WM, WN, S = _plan_kxk(OH, OW, CI, CO, KH, KW)
  if S == 1:
    out = Tensor.empty(1, OH, OW, CO, dtype=dtypes.half, device=x.device)
    fxn = _wmma_kxk_kernel(IH, IW, CI, CO, KH, KW, SH, SW, PT, PL, PB, PR, BM, BN, BK, WM, WN, 1, has_bias, act, has_res)
    args = [out, x, wp]
    if has_bias: args.append(bias)
    if has_res: args.append(res)
    return Tensor.custom_kernel(*args, fxn=fxn)[0]
  else:
    part = Tensor.empty(S, OH * OW, CO, dtype=dtypes.float, device=x.device)
    fxn = _wmma_kxk_kernel(IH, IW, CI, CO, KH, KW, SH, SW, PT, PL, PB, PR, BM, BN, BK, WM, WN, S, False, None, False)
    p = Tensor.custom_kernel(part, x, wp, fxn=fxn)[0]
    out = Tensor.empty(1, OH, OW, CO, dtype=dtypes.half, device=x.device)
    red = _splitk_reduce_kernel(OH * OW, CO, S, has_bias, act, has_res, False)
    rargs = [out, p]
    if has_bias: rargs.append(bias)
    if has_res: rargs.append(res)
    return Tensor.custom_kernel(*rargs, fxn=red)[0]


# ---------------------------------------------------------------------------
# 5. NHWC Depthwise Conv (3x3 s1/s2, 5x5 s1) + fused bias/act/residual
# ---------------------------------------------------------------------------
@functools.cache
def _nhwc_dwconv_kernel(IH:int, IW:int, C:int, K:int, S:int, P:int, has_bias:bool, act:Optional[str], has_res:bool) -> callable:
  OH = (IH + 2 * P - K) // S + 1
  OW = (IW + 2 * P - K) // S + 1
  VEC = 4 if C % 4 == 0 else (2 if C % 2 == 0 else 1)
  CV = C // VEC
  TOTAL = OH * OW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  kname = f"ly_dw{K}x{K}_s{S}_{IH}x{IW}_{C}_{act or 'none'}_r{int(has_res)}"

  def kernel(Y:UOp, X:UOp, W:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    cv = idx_v % CV
    pix = idx_v // CV
    oh = pix // OW
    ow = pix % OW
    c0 = cv * VEC

    Xf = X.reshape(IH * IW * C)
    Wf = W.reshape(K * K * C)
    Bf = bias.reshape(C) if has_bias else None
    Rf = res.reshape(OH * OW * C) if has_res else None
    Yf = Y.reshape(OH * OW * C)

    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    c = c0 + u
    acc = Bf.index(c.valid(valid_t) if valid_t is not None else c).load().cast(dtypes.float) if has_bias else UOp.const(0.0, dtypes.float)

    for r in range(K):
      ih = oh * S - P + r
      in_h = (ih >= 0) & (ih < IH)
      for s in range(K):
        iw = ow * S - P + s
        in_hw = in_h & (iw >= 0) & (iw < IW)
        if valid_t is not None: in_hw = in_hw & valid_t
        xv = Xf.index(((ih * IW + iw) * C + c).valid(in_hw)).load().cast(dtypes.float)
        widx = (r * K + s) * C + c
        wv = Wf.index(widx.valid(valid_t) if valid_t is not None else widx).load().cast(dtypes.float)
        acc = acc + xv * wv

    acc = _apply_act(acc, act)
    if has_res:
      ridx = (oh * OW + ow) * C + c
      acc = acc + Rf.index(ridx.valid(valid_t) if valid_t is not None else ridx).load().cast(dtypes.float)

    yidx = (oh * OW + ow) * C + c
    st = Yf.index(yidx.valid(valid_t) if valid_t is not None else yidx).store(acc.cast(dtypes.half))
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_dwconv(x:Tensor, w_oihw:Tensor, bias:Optional[Tensor]=None, stride:int=1, padding:int=1,
                act:Optional[str]=None, res:Optional[Tensor]=None) -> Tensor:
  _, IH, IW, C = x.shape
  K = w_oihw.shape[2]
  S = stride[0] if isinstance(stride, tuple) else stride
  P = padding[0] if isinstance(padding, tuple) else padding
  OH = (IH + 2 * P - K) // S + 1
  OW = (IW + 2 * P - K) // S + 1
  wp = pack_weight(w_oihw, "dw")
  out = Tensor.empty(1, OH, OW, C, dtype=dtypes.half, device=x.device)
  fxn = _nhwc_dwconv_kernel(IH, IW, C, K, S, P, bias is not None, act, res is not None)
  args = [out, x, wp]
  if bias is not None: args.append(bias)
  if res is not None: args.append(res)
  return Tensor.custom_kernel(*args, fxn=fxn)[0]


# ---------------------------------------------------------------------------
# 6. NHWC MaxPool2d (2x2 s1 pad(0,1,0,1) for StemBlock, 5x5 s1 pad 2 for SPPF)
# ---------------------------------------------------------------------------
@functools.cache
def _nhwc_maxpool_kernel(IH:int, IW:int, C:int, K:int, S:int, PT:int, PL:int, PB:int, PR:int, pad_val:float=-65504.0) -> callable:
  OH = (IH + PT + PB - K) // S + 1
  OW = (IW + PL + PR - K) // S + 1
  VEC = 4 if C % 4 == 0 else (2 if C % 2 == 0 else 1)
  CV = C // VEC
  TOTAL = OH * OW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  kname = f"ly_mp{K}x{K}_{IH}x{IW}_{C}_{'z' if pad_val == 0.0 else 'n'}"

  def kernel(Y:UOp, X:UOp) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    cv = idx_v % CV
    pix = idx_v // CV
    oh = pix // OW
    ow = pix % OW
    c0 = cv * VEC
    Xf = X.reshape(IH * IW * C)
    Yf = Y.reshape(OH * OW * C)
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    c = c0 + u
    pv = UOp.const(pad_val, dtypes.half)
    acc = pv
    for r in range(K):
      ih = oh * S - PT + r
      in_h = (ih >= 0) & (ih < IH)
      for s in range(K):
        iw = ow * S - PL + s
        in_hw = in_h & (iw >= 0) & (iw < IW)
        if valid_t is not None: in_hw = in_hw & valid_t
        v = in_hw.where(Xf.index(((ih * IW + iw) * C + c).valid(in_hw)).load(), pv)
        acc = acc.maximum(v) if (r > 0 or s > 0) else v
    yidx = (oh * OW + ow) * C + c
    st = Yf.index(yidx.valid(valid_t) if valid_t is not None else yidx).store(acc)
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_maxpool(x:Tensor, K:int, S:int=1, PT:int=0, PL:int=0, PB:int=0, PR:int=0, pad_val:float=-65504.0) -> Tensor:
  _, IH, IW, C = x.shape
  OH = (IH + PT + PB - K) // S + 1
  OW = (IW + PL + PR - K) // S + 1
  out = Tensor.empty(1, OH, OW, C, dtype=dtypes.half, device=x.device)
  return Tensor.custom_kernel(out, x, fxn=_nhwc_maxpool_kernel(IH, IW, C, K, S, PT, PL, PB, PR, pad_val))[0]


# ---------------------------------------------------------------------------
# 7. NHWC Interpolate (nearest & bilinear, align_corners=False) + optional add
# ---------------------------------------------------------------------------
@functools.cache
def _nhwc_resize_kernel(IH:int, IW:int, OH:int, OW:int, C:int, mode:str, has_add:bool) -> callable:
  VEC = 4 if C % 4 == 0 else (2 if C % 2 == 0 else 1)
  CV = C // VEC
  TOTAL = OH * OW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  kname = f"ly_res_{mode}_{IH}x{IW}_to_{OH}x{OW}_{C}_a{int(has_add)}"

  def kernel(Y:UOp, X:UOp, Add:UOp|None=None) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    cv = idx_v % CV
    pix = idx_v // CV
    oh = pix // OW
    ow = pix % OW
    c0 = cv * VEC
    Xf = X.reshape(IH * IW * C)
    Yf = Y.reshape(OH * OW * C)
    Af = Add.reshape(OH * OW * C) if has_add else None
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    c = c0 + u

    if mode == "nearest":
      ih = (oh * IH) // OH
      iw = (ow * IW) // OW
      xidx = (ih * IW + iw) * C + c
      val = Xf.index(xidx.valid(valid_t) if valid_t is not None else xidx).load().cast(dtypes.float)
    else:
      # bilinear align_corners=False: y = (oh + 0.5) * (IH / OH) - 0.5
      sy = UOp.const(float(IH) / float(OH), dtypes.float)
      sx = UOp.const(float(IW) / float(OW), dtypes.float)
      yf = (oh.cast(dtypes.float) + UOp.const(0.5, dtypes.float)) * sy - UOp.const(0.5, dtypes.float)
      xf = (ow.cast(dtypes.float) + UOp.const(0.5, dtypes.float)) * sx - UOp.const(0.5, dtypes.float)
      yf = yf.maximum(UOp.const(0.0, dtypes.float)).minimum(UOp.const(float(IH - 1), dtypes.float))
      xf = xf.maximum(UOp.const(0.0, dtypes.float)).minimum(UOp.const(float(IW - 1), dtypes.float))
      y0 = yf.trunc().cast(dtypes.int32)
      x0 = xf.trunc().cast(dtypes.int32)
      y1 = (y0 + 1).minimum(UOp.const(IH - 1, dtypes.int32))
      x1 = (x0 + 1).minimum(UOp.const(IW - 1, dtypes.int32))
      wy = yf - y0.cast(dtypes.float)
      wx = xf - x0.cast(dtypes.float)
      one = UOp.const(1.0, dtypes.float)
      def ld(yy, xx):
        xi = (yy * IW + xx) * C + c
        return Xf.index(xi.valid(valid_t) if valid_t is not None else xi).load().cast(dtypes.float)
      top = ld(y0, x0) * (one - wx) + ld(y0, x1) * wx
      bot = ld(y1, x0) * (one - wx) + ld(y1, x1) * wx
      val = top * (one - wy) + bot * wy

    if has_add:
      aidx = (oh * OW + ow) * C + c
      val = val + Af.index(aidx.valid(valid_t) if valid_t is not None else aidx).load().cast(dtypes.float)
    yidx = (oh * OW + ow) * C + c
    st = Yf.index(yidx.valid(valid_t) if valid_t is not None else yidx).store(val.cast(dtypes.half))
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_resize(x:Tensor, OH:int, OW:int, mode:str="nearest", add:Optional[Tensor]=None) -> Tensor:
  _, IH, IW, C = x.shape
  out = Tensor.empty(1, OH, OW, C, dtype=dtypes.half, device=x.device)
  fxn = _nhwc_resize_kernel(IH, IW, OH, OW, C, mode, add is not None)
  if add is not None:
    return Tensor.custom_kernel(out, x, add, fxn=fxn)[0]
  return Tensor.custom_kernel(out, x, fxn=fxn)[0]


# ---------------------------------------------------------------------------
# 8. NHWC Channel Concat, Split-Half, and Elementwise Add (all coalesced v4)
# ---------------------------------------------------------------------------
@functools.cache
def _nhwc_cat_kernel(HW:int, cs:tuple[int, ...]) -> callable:
  CTOT = sum(cs)
  VEC = 4 if all(c % 4 == 0 for c in cs) else (2 if all(c % 2 == 0 for c in cs) else 1)
  CV = CTOT // VEC
  TOTAL = HW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  offs = []
  cur = 0
  for c in cs:
    offs.append((cur // VEC, (cur + c) // VEC, c))
    cur += c
  kname = f"ly_cat_{HW}_" + "_".join(map(str, cs))

  def kernel(Y:UOp, *Xs:UOp) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    cv = idx_v % CV
    pix = idx_v // CV
    Yf = Y.reshape(HW * CTOT)
    Xfs = [x.reshape(HW * c) for x, c in zip(Xs, cs)]
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    # Branchless chained select over slices (each load gated by slice membership)
    val = UOp.const(0.0, dtypes.half)
    for (lo, hi, c), Xf in zip(offs, Xfs):
      cond = (cv >= lo) & (cv < hi) if lo > 0 else (cv < hi)
      if valid_t is not None: cond = cond & valid_t
      lc = (cv - lo) * VEC + u
      lv = Xf.index((pix * c + lc).valid(cond)).load()
      val = cond.where(lv, val)
    yidx = pix * CTOT + cv * VEC + u
    st = Yf.index(yidx.valid(valid_t) if valid_t is not None else yidx).store(val)
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_cat(xs:list[Tensor]) -> Tensor:
  _, H, W, _ = xs[0].shape
  cs = tuple(x.shape[3] for x in xs)
  out = Tensor.empty(1, H, W, sum(cs), dtype=dtypes.half, device=xs[0].device)
  return Tensor.custom_kernel(out, *xs, fxn=_nhwc_cat_kernel(H * W, cs))[0]


@functools.cache
def _nhwc_split2_kernel(HW:int, half_c:int) -> callable:
  VEC = 4 if half_c % 4 == 0 else (2 if half_c % 2 == 0 else 1)
  CV = half_c // VEC
  TOTAL = HW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  kname = f"ly_split2_{HW}_{half_c}"

  def kernel(Y0:UOp, Y1:UOp, X:UOp) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    cv = idx_v % CV
    pix = idx_v // CV
    Xf = X.reshape(HW * 2 * half_c)
    Y0f = Y0.reshape(HW * half_c)
    Y1f = Y1.reshape(HW * half_c)
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    c = cv * VEC + u
    x0 = pix * (2 * half_c) + c
    x1 = x0 + half_c
    y = pix * half_c + c
    v0 = Xf.index(x0.valid(valid_t) if valid_t is not None else x0).load()
    v1 = Xf.index(x1.valid(valid_t) if valid_t is not None else x1).load()
    s0 = Y0f.index(y.valid(valid_t) if valid_t is not None else y).store(v0)
    s1 = Y1f.index(y.valid(valid_t) if valid_t is not None else y).store(v1)
    st = UOp.group(s0, s1)
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_split2(x:Tensor) -> tuple[Tensor, Tensor]:
  _, H, W, C = x.shape
  half_c = C // 2
  y0 = Tensor.empty(1, H, W, half_c, dtype=dtypes.half, device=x.device)
  y1 = Tensor.empty(1, H, W, half_c, dtype=dtypes.half, device=x.device)
  o0, o1, _ = Tensor.custom_kernel(y0, y1, x, fxn=_nhwc_split2_kernel(H * W, half_c))
  return o0, o1


@functools.cache
def _nhwc_add_kernel(NEL:int) -> callable:
  VEC = 4 if NEL % 4 == 0 else 1
  TOTAL = NEL // VEC
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  kname = f"ly_add_{NEL}"

  def kernel(Y:UOp, A:UOp, B:UOp) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    Af, Bf, Yf = A.reshape(NEL), B.reshape(NEL), Y.reshape(NEL)
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    idx = idx_v * VEC + u
    av = Af.index(idx.valid(valid_t) if valid_t is not None else idx).load().cast(dtypes.float)
    bv = Bf.index(idx.valid(valid_t) if valid_t is not None else idx).load().cast(dtypes.float)
    st = Yf.index(idx.valid(valid_t) if valid_t is not None else idx).store((av + bv).cast(dtypes.half))
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_add(a:Tensor, b:Tensor) -> Tensor:
  out = Tensor.empty(*a.shape, dtype=dtypes.half, device=a.device)
  nel = 1
  for s in a.shape: nel *= s
  return Tensor.custom_kernel(out, a, b, fxn=_nhwc_add_kernel(nel))[0]


# ---------------------------------------------------------------------------
# 9. Head flat concat: concat 3 NHWC scales [(1,H0,W0,C), (1,H1,W1,C), (1,H2,W2,C)]
#    directly into (1, H0*W0+H1*W1+H2*W2, C) with optional sigmoid (ZERO transpose!)
# ---------------------------------------------------------------------------
@functools.cache
def _flat_cat3_kernel(N0:int, N1:int, N2:int, C:int, do_sigmoid:bool) -> callable:
  NT = N0 + N1 + N2
  NEL = NT * C
  VEC = 4 if C % 4 == 0 else 1
  TOTAL = NEL // VEC
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  E0 = N0 * C
  E1 = (N0 + N1) * C
  kname = f"ly_flat3_{N0}_{N1}_{N2}_{C}_s{int(do_sigmoid)}"

  def kernel(Y:UOp, X0:UOp, X1:UOp, X2:UOp) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    idx_v = blk * THREADS + tid
    valid_t = idx_v < TOTAL if TOTAL % THREADS != 0 else None
    X0f, X1f, X2f, Yf = X0.reshape(N0 * C), X1.reshape(N1 * C), X2.reshape(N2 * C), Y.reshape(NEL)
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    idx = idx_v * VEC + u
    c0 = idx < E0
    c1 = (idx >= E0) & (idx < E1)
    c2 = idx >= E1
    if valid_t is not None:
      c0 = c0 & valid_t; c1 = c1 & valid_t; c2 = c2 & valid_t
    v0 = X0f.index(idx.valid(c0)).load()
    v1 = X1f.index((idx - E0).valid(c1)).load()
    v2 = X2f.index((idx - E1).valid(c2)).load()
    val = c0.where(v0, c1.where(v1, v2))
    if do_sigmoid:
      vf = val.cast(dtypes.float)
      vf = (UOp.const(1.0, dtypes.float) + (vf * UOp.const(-1.0, dtypes.float)).exp()).reciprocal()
      val = vf.cast(dtypes.half)
    st = Yf.index(idx.valid(valid_t) if valid_t is not None else idx).store(val)
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_flat_cat3(xs:list[Tensor], do_sigmoid:bool=False) -> Tensor:
  assert len(xs) == 3
  n0 = xs[0].shape[1] * xs[0].shape[2]
  n1 = xs[1].shape[1] * xs[1].shape[2]
  n2 = xs[2].shape[1] * xs[2].shape[2]
  C = xs[0].shape[3]
  out = Tensor.empty(1, n0 + n1 + n2, C, dtype=dtypes.half, device=xs[0].device)
  return Tensor.custom_kernel(out, xs[0], xs[1], xs[2], fxn=_flat_cat3_kernel(n0, n1, n2, C, do_sigmoid))[0]
