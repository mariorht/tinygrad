"""Custom fp16->fp32 Turing WMMA UOp kernels for RF-DETR (CUDA sm_75+).

Provides:
  - Fused Flash-Attention-2 WMMA (m16n8k8, fp16 Q/K/V -> fp32 (B, N, C), zero N*N VRAM)
  - Shared-memory tiled WMMA GEMM reading fp32/fp16 activations with on-the-fly fp16 cast,
    fused bias, exact GELU / ReLU / SiLU, and residual add
  - Fused QKV and QK/V projections writing (B, H, N, D) fp16 directly for Flash-Attention
  - NHWC Implicit-GEMM 3x3 WMMA convolution for the C2f projector (no im2col copy)
  - Fused mask-logits WMMA GEMM (qf @ sp^T + bias, no sp transpose copy)
  - Tree-reduced vectorized LayerNorm (+ optional fused SiLU) and vectorized NHWC DWConv3x3
"""
from __future__ import annotations

import functools, math, weakref
from typing import Optional

from tinygrad import Tensor, UOp, dtypes, Device
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import prod
from tinygrad.uop.ops import AxisType, KernelInfo


def rfdetr_wmma_supported(x:Tensor) -> bool:
  dev = x.device
  if not isinstance(dev, str) or dev.split(":")[0] != "CUDA": return False
  arch = Device[dev].renderer.target.arch
  return arch.startswith("sm_") and int(arch[3:]) >= 75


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


def _apply_act(val:UOp, act:Optional[str]) -> UOp:
  if act == "relu": return val.maximum(UOp.const(0.0, dtypes.float))
  if act == "silu": return val * (UOp.const(1.0, dtypes.float) + (val * UOp.const(-1.0, dtypes.float)).exp()).reciprocal()
  if act == "gelu": return _gelu_exact_uop(val)
  return val


def _contig(t:Tensor) -> Tensor:
  return t if t.uop.contiguous_view() is not None else t.contiguous()


# ---------------------------------------------------------------------------
# 1. Fused Flash-Attention-2 WMMA (B, H, N, D) fp16 -> (B, N, H*D) fp32
# ---------------------------------------------------------------------------
@functools.cache
def _flash_attn_kernel(B:int, H:int, N:int, D:int, scale:float, BM:int=64, BN:int=32) -> callable:
  assert D % 8 == 0 and BM % 16 == 0 and BN % 8 == 0
  WARPS = BM // 16
  THREADS = WARPS * 32
  ND = D // 8
  NB = BN // 8
  K_TILES = (N + BN - 1) // BN
  STRIDE_D = D + 8
  VEC_D = 4 if (D % 4 == 0 and (BN * D) % (THREADS * 4) == 0) else 2
  kname = f"rf_fa2_{B}_{H}_{N}_{D}_{BM}x{BN}"

  def kernel(Out:UOp, Q:UOp, K:UOp, V:UOp) -> UOp:
    bm = UOp.range((N + BM - 1) // BM, 0, AxisType.GLOBAL)
    bh = UOp.range(B * H, 1, AxisType.GLOBAL)
    w = UOp.range(WARPS, 2, AxisType.LOCAL)
    lane = UOp.range(32, -1, AxisType.WARP)
    tid = w * 32 + lane
    g = lane // 4
    t = lane % 4

    b_idx = bh // H if B > 1 else UOp.const(0, dtypes.int32)
    h_idx = bh % H if B > 1 else bh

    Qf = Q.reshape(B * H * N * D)
    Kf = K.reshape(B * H * N * D)
    Vf = V.reshape(B * H * N * D)
    Of = Out.reshape(B * N * H * D)
    bh_off = bh * (N * D)

    Ks = UOp.placeholder((BN * STRIDE_D,), dtypes.half, slot=0, addrspace=AddrSpace.LOCAL)
    Vs = UOp.placeholder((BN * STRIDE_D,), dtypes.half, slot=1, addrspace=AddrSpace.LOCAL)
    Red = UOp.placeholder((WARPS * 16 * 4,), dtypes.float, slot=2, addrspace=AddrSpace.LOCAL)

    qg0 = bm * BM + w * 16 + g
    qg1 = qg0 + 8
    need_qm = (N % BM != 0)
    Qr = []
    for kd in range(ND):
      d0 = kd * 8 + t * 2
      i0 = bh_off + qg0 * D + d0
      i1 = bh_off + qg1 * D + d0
      if need_qm:
        v0 = qg0 < N; v1 = qg1 < N
        Qr.append(UOp.stack(Qf.index(i0.valid(v0)).load(), Qf.index((i0 + 1).valid(v0)).load(),
                            Qf.index(i1.valid(v1)).load(), Qf.index((i1 + 1).valid(v1)).load()))
      else:
        Qr.append(UOp.stack(Qf.index(i0).load(), Qf.index(i0 + 1).load(),
                            Qf.index(i1).load(), Qf.index(i1 + 1).load()))

    O_acc = UOp.placeholder((ND, 4), dtypes.float, slot=3, addrspace=AddrSpace.REG)
    O_acc = O_acc.after(O_acc.store(O_acc.zeros_like(buffer=False)))
    m_reg = UOp.placeholder((2,), dtypes.float, slot=4, addrspace=AddrSpace.REG)
    l_reg = UOp.placeholder((2,), dtypes.float, slot=5, addrspace=AddrSpace.REG)
    neg_inf = UOp.const(-1e30, dtypes.float)
    zero_f = UOp.const(0.0, dtypes.float)
    m_reg = m_reg.after(UOp.group(m_reg[0].store(neg_inf), m_reg[1].store(neg_inf)))
    l_reg = l_reg.after(UOp.group(l_reg[0].store(zero_f), l_reg[1].store(zero_f)))
    scale_c = UOp.const(float(scale), dtypes.float)

    kt = UOp.range(K_TILES, 100)
    cpr_d = D // VEC_D
    nk = (BN * D) // (THREADS * VEC_D)
    k_st, v_st = [], []
    need_kn = (N % BN != 0)
    for s in range(nk):
      l = s * THREADS + tid
      ki = l // cpr_d
      dc = (l % cpr_d) * VEC_D
      kg = kt * BN + ki
      valid_k = (kg < N)
      uk = UOp.range(VEC_D, 300 + s, AxisType.UPCAST)
      idxk = bh_off + kg * D + dc + uk
      kv = Kf.index(idxk.valid(valid_k) if need_kn else idxk).load()
      k_st.append(Ks.index(ki * STRIDE_D + dc + uk).store(kv).end(uk))
      uv = UOp.range(VEC_D, 400 + s, AxisType.UPCAST)
      idxv = bh_off + kg * D + dc + uv
      vv = Vf.index(idxv.valid(valid_k) if need_kn else idxv).load()
      v_st.append(Vs.index(ki * STRIDE_D + dc + uv).store(vv).end(uv))

    bar_kv = UOp.barrier(UOp.group(*k_st), UOp.group(*v_st))
    Ks_r = Ks.after(bar_kv)
    Vs_r = Vs.after(bar_kv)

    S_tiles = [UOp.const((0.0, 0.0, 0.0, 0.0), dtypes.float) for _ in range(NB)]
    for kd in range(ND):
      d0 = kd * 8 + t * 2
      q_frag = Qr[kd]
      for nb in range(NB):
        c0 = (nb * 8 + g) * STRIDE_D + d0
        k_frag = UOp.stack(Ks_r.index(c0).load(), Ks_r.index(c0 + 1).load())
        S_tiles[nb] = UOp.wmma(q_frag, k_frag, S_tiles[nb], (8, 16, 8), 32)

    s_row0, s_row1 = [], []
    lm0, lm1 = neg_inf, neg_inf
    for nb in range(NB):
      k0 = kt * BN + nb * 8 + t * 2
      k1 = k0 + 1
      v00 = S_tiles[nb].index(0) * scale_c
      v01 = S_tiles[nb].index(1) * scale_c
      v10 = S_tiles[nb].index(2) * scale_c
      v11 = S_tiles[nb].index(3) * scale_c
      if need_kn:
        c0 = k0 < N; c1 = k1 < N
        v00 = c0.where(v00, neg_inf); v10 = c0.where(v10, neg_inf)
        v01 = c1.where(v01, neg_inf); v11 = c1.where(v11, neg_inf)
      s_row0.append((v00, v01))
      s_row1.append((v10, v11))
      lm0 = lm0.maximum(v00).maximum(v01)
      lm1 = lm1.maximum(v10).maximum(v11)

    rbase0 = (w * 16 + g) * 4
    rbase1 = (w * 16 + g + 8) * 4
    st_rm = UOp.group(Red.index(rbase0 + t).store(lm0), Red.index(rbase1 + t).store(lm1))
    Red_m = Red.after(UOp.barrier(st_rm))
    rmax0 = Red_m.index(rbase0).load().maximum(Red_m.index(rbase0 + 1).load()).maximum(Red_m.index(rbase0 + 2).load()).maximum(Red_m.index(rbase0 + 3).load())
    rmax1 = Red_m.index(rbase1).load().maximum(Red_m.index(rbase1 + 1).load()).maximum(Red_m.index(rbase1 + 2).load()).maximum(Red_m.index(rbase1 + 3).load())

    m_old0 = m_reg.after(kt)[0]; m_old1 = m_reg.after(kt)[1]
    l_old0 = l_reg.after(kt)[0]; l_old1 = l_reg.after(kt)[1]
    m_new0 = m_old0.maximum(rmax0); m_new1 = m_old1.maximum(rmax1)
    alpha0 = (m_old0 - m_new0).exp(); alpha1 = (m_old1 - m_new1).exp()

    P_frags = []
    lsum0, lsum1 = zero_f, zero_f
    for nb in range(NB):
      v00, v01 = s_row0[nb]; v10, v11 = s_row1[nb]
      p00 = (v00 - m_new0).exp(); p01 = (v01 - m_new0).exp()
      p10 = (v10 - m_new1).exp(); p11 = (v11 - m_new1).exp()
      if need_kn:
        k0 = kt * BN + nb * 8 + t * 2; k1 = k0 + 1
        c0 = k0 < N; c1 = k1 < N
        p00 = c0.where(p00, zero_f); p10 = c0.where(p10, zero_f)
        p01 = c1.where(p01, zero_f); p11 = c1.where(p11, zero_f)
      lsum0 = lsum0 + p00 + p01
      lsum1 = lsum1 + p10 + p11
      P_frags.append(UOp.stack(p00.cast(dtypes.half), p01.cast(dtypes.half),
                               p10.cast(dtypes.half), p11.cast(dtypes.half)))

    st_rs = UOp.group(Red.after(Red_m).index(rbase0 + t).store(lsum0), Red.after(Red_m).index(rbase1 + t).store(lsum1))
    Red_s = Red.after(UOp.barrier(st_rs))
    rsum0 = Red_s.index(rbase0).load() + Red_s.index(rbase0 + 1).load() + Red_s.index(rbase0 + 2).load() + Red_s.index(rbase0 + 3).load()
    rsum1 = Red_s.index(rbase1).load() + Red_s.index(rbase1 + 1).load() + Red_s.index(rbase1 + 2).load() + Red_s.index(rbase1 + 3).load()
    l_new0 = l_old0 * alpha0 + rsum0
    l_new1 = l_old1 * alpha1 + rsum1

    o_cur = []
    for nd in range(ND):
      o0 = O_acc.after(kt)[nd, 0] * alpha0
      o1 = O_acc.after(kt)[nd, 1] * alpha0
      o2 = O_acc.after(kt)[nd, 2] * alpha1
      o3 = O_acc.after(kt)[nd, 3] * alpha1
      o_cur.append(UOp.stack(o0, o1, o2, o3))

    for nb in range(NB):
      k0 = nb * 8 + t * 2
      p_frag = P_frags[nb]
      for nd in range(ND):
        d_col = nd * 8 + g
        v_frag = UOp.stack(Vs_r.index(k0 * STRIDE_D + d_col).load(),
                           Vs_r.index((k0 + 1) * STRIDE_D + d_col).load())
        o_cur[nd] = UOp.wmma(p_frag, v_frag, o_cur[nd], (8, 16, 8), 32)

    o_st = [O_acc[nd, e].store(o_cur[nd].index(e)) for nd in range(ND) for e in range(4)]
    ml_st = [m_reg[0].store(m_new0), m_reg[1].store(m_new1), l_reg[0].store(l_new0), l_reg[1].store(l_new1)]
    loop_end = UOp.group(*o_st, *ml_st).barrier().end(kt)

    O_fin = O_acc.after(loop_end)
    l_fin = l_reg.after(loop_end)
    inv_l0 = l_fin[0].reciprocal(); inv_l1 = l_fin[1].reciprocal()

    C = H * D
    out_st = []
    for nd in range(ND):
      d0 = nd * 8 + t * 2
      for row_i, (qg, inv_l) in enumerate([(qg0, inv_l0), (qg1, inv_l1)]):
        v0 = O_fin[nd, row_i * 2] * inv_l
        v1 = O_fin[nd, row_i * 2 + 1] * inv_l
        u = UOp.range(2, 700 + nd * 4 + row_i, AxisType.UPCAST)
        vv = (u < 1).where(v0, v1)
        oidx = (b_idx * N + qg) * C + h_idx * D + d0 + u
        out_st.append(Of.index(oidx.valid(qg < N) if need_qm else oidx).store(vv).end(u))

    return UOp.group(*out_st).end(w, lane).end(bh, bm).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def flash_attn_fp16(q:Tensor, k:Tensor, v:Tensor, scale:float) -> Tensor:
  B, H, N, D = q.shape
  BN = 64 if (1500 <= N <= 2500 and D == 64) else 32
  out = Tensor.empty(B, N, H * D, dtype=dtypes.float, device=q.device)
  return Tensor.custom_kernel(out, _contig(q), _contig(k), _contig(v), fxn=_flash_attn_kernel(B, H, N, D, float(scale), 64, BN))[0]


# ---------------------------------------------------------------------------
# 2. Split-K reduce for fp16 WMMA GEMM -> fp32 (or fp16) + bias + act + res
# ---------------------------------------------------------------------------
@functools.cache
def _sk_reduce_kernel(M:int, N:int, S:int, has_bias:bool, act:Optional[str], has_res:bool, out_f16:bool, scalar_bias:bool=False) -> callable:
  MN = M * N
  VEC = 4 if (MN % 4 == 0 and N % 4 == 0) else 1
  THREADS = 128
  BLOCKS = (MN // VEC + THREADS - 1) // THREADS
  kname = f"rf_skred_{M}_{N}_{S}_b{int(has_bias)}_{act or 'none'}_r{int(has_res)}_h{int(out_f16)}_sb{int(scalar_bias)}"

  def kernel(out:UOp, part:UOp, bias:UOp|None=None, res:UOp|None=None) -> UOp:
    blk = UOp.range(BLOCKS, 0, AxisType.GLOBAL)
    tid = UOp.range(THREADS, 1, AxisType.LOCAL)
    pf = part.reshape(S * MN)
    of = out.reshape(MN)
    bf = bias.reshape(1 if scalar_bias else N) if has_bias else None
    rf = res.reshape(MN) if has_res else None
    u = UOp.range(VEC, 2, AxisType.UPCAST) if VEC > 1 else UOp.const(0, dtypes.int32)
    idx = (blk * THREADS + tid) * VEC + u
    valid = idx < MN if (MN // VEC) % THREADS != 0 else None
    acc = UOp.const(0.0, dtypes.float)
    for s in range(S):
      pidx = s * MN + idx
      acc = acc + pf.index(pidx.valid(valid) if valid is not None else pidx).load()
    if has_bias:
      if scalar_bias:
        acc = acc + bf.index(UOp.const(0, dtypes.int32)).load().cast(dtypes.float)
      else:
        n_i = idx % N
        acc = acc + bf.index(n_i.valid(valid) if valid is not None else n_i).load().cast(dtypes.float)
    acc = _apply_act(acc, act)
    if has_res:
      acc = acc + rf.index(idx.valid(valid) if valid is not None else idx).load().cast(dtypes.float)
    st = of.index(idx.valid(valid) if valid is not None else idx).store(acc.cast(dtypes.half) if out_f16 else acc)
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


# ---------------------------------------------------------------------------
# 3. Shared-memory tiled WMMA GEMM: A[M, K] (f32 or f16) @ B[N, K]^T (f16 or f32)
#    Casts inputs to half on-the-fly into shared memory, accumulates in fp32,
#    fuses bias + GELU/ReLU/SiLU + residual, outputs fp32 (or fp16).
# ---------------------------------------------------------------------------
def _plan_rf_gemm(M:int, N:int, K:int) -> tuple[int, int, int, int, int, int]:
  if N <= 32:
    BM, BN, WM, WN = (64, 32, 2, 2) if M >= 256 else (32, 32, 2, 2)
  elif M <= 400 and N <= 512:
    BM, BN, WM, WN = 64, 64, 2, 2
  elif M <= 400 and N >= 1024:
    BM, BN, WM, WN = 64, 64, 2, 2
  elif M >= 1600 and N >= 1024:
    BM, BN, WM, WN = 128, 64, 2, 2
  elif M >= 1600 and N >= 256:
    BM, BN, WM, WN = 64, 64, 2, 2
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
def _rf_wmma_gemm_kernel(M:int, N:int, K:int, BM:int, BN:int, BK:int, WM:int, WN:int, S:int,
                         a_f16:bool, b_f16:bool, has_bias:bool, act:Optional[str], has_res:bool,
                         out_f16:bool, scalar_bias:bool=False) -> callable:
  THREADS = WM * WN * 32
  WARP_M = BM // WM
  WARP_N = BN // WN
  assert WARP_M % 16 == 0 and WARP_N % 8 == 0 and BK % 8 == 0
  RM, RN, KS = WARP_M // 16, WARP_N // 8, BK // 8
  VEC = 4 if (BK % 4 == 0 and K % 4 == 0 and (BM * BK) % (THREADS * 4) == 0 and (BN * BK) % (THREADS * 4) == 0) else (
        2 if (BK % 2 == 0 and K % 2 == 0 and (BM * BK) % (THREADS * 2) == 0 and (BN * BK) % (THREADS * 2) == 0) else 1)
  KT = (K + BK - 1) // BK
  TILES_PER = (KT + S - 1) // S if S > 1 else KT
  stride = BK + 8
  kname = f"rf_g_{M}_{N}_{K}_{BM}x{BN}x{BK}_sk{S}_a{int(a_f16)}b{int(b_f16)}_{act or 'n'}_r{int(has_res)}_o{int(out_f16)}_sb{int(scalar_bias)}"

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
        if not a_f16: val = val.cast(dtypes.half)
        a_st.append(As.index(mi * stride + kc + u).store(val).end(u))
      else:
        idx = mg * K + kg
        val = Af.index(idx.valid((mg < M) & (kg < K)) if need_ma else idx).load()
        if not a_f16: val = val.cast(dtypes.half)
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
        if not b_f16: val = val.cast(dtypes.half)
        b_st.append(Bs.index(ni * stride + kc + u).store(val).end(u))
      else:
        idx = ng * K + kg
        val = Bf.index(idx.valid((ng < N) & (kg < K)) if need_nb else idx).load()
        if not b_f16: val = val.cast(dtypes.half)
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
    acc_st = [acc[rm, rn, e].store(cur_m[rm][rn].index(e)) for rm in range(RM) for rn in range(RN) for e in range(4)]
    acc_final = acc.after(UOp.group(*acc_st).barrier().end(kt))

    out_dt = dtypes.half if (out_f16 and S == 1) else dtypes.float
    Cf = C.reshape(S * M * N) if S > 1 else C.reshape(M * N)
    c_off = ks_blk * (M * N) if S > 1 else 0
    bf = bias.reshape(1 if scalar_bias else N) if (has_bias and S == 1) else None
    rf = res.reshape(M * N) if (has_res and S == 1) else None
    sb_val = bf.index(UOp.const(0, dtypes.int32)).load().cast(dtypes.float) if (has_bias and scalar_bias and S == 1) else None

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
                val = val + (sb_val if scalar_bias else bf.index(ng.valid(ng < N) if N % BN != 0 else ng).load().cast(dtypes.float))
              val = _apply_act(val, act)
              if has_res:
                ridx = mg * N + ng
                val = val + rf.index(ridx.valid((mg < M) & (ng < N)) if (M % BM != 0 or N % BN != 0) else ridx).load().cast(dtypes.float)
            vals.append(val.cast(out_dt))
          if N % 2 == 0:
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


def wmma_linear(x:Tensor, w_nk:Tensor, bias:Optional[Tensor]=None, act:Optional[str]=None,
                residual:Optional[Tensor]=None, out_f16:bool=False, scalar_bias:bool=False) -> Tensor:
  lead = x.shape[:-1]
  K = x.shape[-1]
  M = prod(lead) if lead else 1
  N = w_nk.shape[0]
  assert w_nk.shape == (N, K), (w_nk.shape, N, K)
  x2 = _contig(x.reshape(M, K))
  w2 = _contig(w_nk)
  a_f16 = (x2.dtype == dtypes.float16)
  b_f16 = (w2.dtype == dtypes.float16)
  has_bias = bias is not None
  has_res = residual is not None
  b2 = _contig(bias) if has_bias else None
  r2 = _contig(residual.reshape(M, N)) if has_res else None
  BM, BN, BK, WM, WN, S = _plan_rf_gemm(M, N, K)
  out_dt = dtypes.half if out_f16 else dtypes.float
  if S == 1:
    out = Tensor.empty(M, N, dtype=out_dt, device=x.device)
    fxn = _rf_wmma_gemm_kernel(M, N, K, BM, BN, BK, WM, WN, 1, a_f16, b_f16, has_bias, act, has_res, out_f16, scalar_bias)
    args = [out, x2, w2]
    if has_bias: args.append(b2)
    if has_res: args.append(r2)
    y = Tensor.custom_kernel(*args, fxn=fxn)[0]
  else:
    part = Tensor.empty(S, M, N, dtype=dtypes.float, device=x.device)
    fxn = _rf_wmma_gemm_kernel(M, N, K, BM, BN, BK, WM, WN, S, a_f16, b_f16, False, None, False, False, False)
    p = Tensor.custom_kernel(part, x2, w2, fxn=fxn)[0]
    out = Tensor.empty(M, N, dtype=out_dt, device=x.device)
    red = _sk_reduce_kernel(M, N, S, has_bias, act, has_res, out_f16, scalar_bias)
    rargs = [out, p]
    if has_bias: rargs.append(b2)
    if has_res: rargs.append(r2)
    y = Tensor.custom_kernel(*rargs, fxn=red)[0]
  return y.reshape(*lead, N)


# ---------------------------------------------------------------------------
# 4. Fused QKV / QK / V WMMA projections -> (B, H, N, D) fp16 directly
# ---------------------------------------------------------------------------
@functools.cache
def _rf_wmma_proj_heads_kernel(B:int, Ntok:int, H:int, D:int, nparts:int, BM:int, BN:int, BK:int, WM:int, WN:int) -> callable:
  # Computes X[B*Ntok, C] (f32) @ W[nparts*C, C]^T (f16) + bias[nparts*C] (f32)
  # Writes nparts separate (B, H, Ntok, D) fp16 buffers!
  C = H * D
  M = B * Ntok
  N = nparts * C
  K = C
  THREADS = WM * WN * 32
  WARP_M, WARP_N = BM // WM, BN // WN
  RM, RN, KS = WARP_M // 16, WARP_N // 8, BK // 8
  VEC = 4 if (BK % 4 == 0 and K % 4 == 0 and (BM * BK) % (THREADS * 4) == 0 and (BN * BK) % (THREADS * 4) == 0) else 1
  KT = (K + BK - 1) // BK
  stride = BK + 8
  kname = f"rf_proj{nparts}_{B}_{Ntok}_{H}_{D}_{BM}x{BN}x{BK}"

  def kernel(*args:UOp) -> UOp:
    outs = args[:nparts]
    A, W, bias = args[nparts], args[nparts + 1], args[nparts + 2]
    bm = UOp.range((M + BM - 1) // BM, 0, AxisType.GLOBAL)
    bn = UOp.range((N + BN - 1) // BN, 1, AxisType.GLOBAL)
    wm = UOp.range(WM, 2, AxisType.LOCAL)
    wn = UOp.range(WN, 3, AxisType.LOCAL)
    lane = UOp.range(32, -1, AxisType.WARP)
    tid = (wm * WN + wn) * 32 + lane

    Af = A.reshape(M * K)
    Wf = W.reshape(N * K)
    bf = bias.reshape(N)
    As = UOp.placeholder((BM * stride,), dtypes.half, slot=0, addrspace=AddrSpace.LOCAL)
    Bs = UOp.placeholder((BN * stride,), dtypes.half, slot=1, addrspace=AddrSpace.LOCAL)
    acc = UOp.placeholder((RM, RN, 4), dtypes.float, slot=2, addrspace=AddrSpace.REG)
    acc = acc.after(acc.store(acc.zeros_like(buffer=False)))
    g, t = lane // 4, lane % 4

    kt = UOp.range(KT, 100)
    cpr = BK // VEC
    na = (BM * BK) // (THREADS * VEC)
    nb = (BN * BK) // (THREADS * VEC)
    need_ma = (M % BM != 0) or (K % BK != 0)
    need_nb = (N % BN != 0) or (K % BK != 0)
    a_st, b_st = [], []
    for s in range(na):
      l = s * THREADS + tid
      mi, kc = l // cpr, (l % cpr) * VEC
      mg, kg = bm * BM + mi, kt * BK + kc
      u = UOp.range(VEC, 200 + s, AxisType.UPCAST)
      idx = mg * K + kg + u
      val = Af.index(idx.valid((mg < M) & (kg < K)) if need_ma else idx).load().cast(dtypes.half)
      a_st.append(As.index(mi * stride + kc + u).store(val).end(u))
    for s in range(nb):
      l = s * THREADS + tid
      ni, kc = l // cpr, (l % cpr) * VEC
      ng, kg = bn * BN + ni, kt * BK + kc
      u = UOp.range(VEC, 300 + s, AxisType.UPCAST)
      idx = ng * K + kg + u
      val = Wf.index(idx.valid((ng < N) & (kg < K)) if need_nb else idx).load()
      b_st.append(Bs.index(ni * stride + kc + u).store(val).end(u))

    bar = UOp.barrier(UOp.group(*a_st), UOp.group(*b_st))
    As_r, Bs_r = As.after(bar), Bs.after(bar)
    cur_m = [[UOp.stack(*[acc.after(kt)[rm, rn, e] for e in range(4)]) for rn in range(RN)] for rm in range(RM)]
    for ks_i in range(KS):
      k0 = ks_i * 8 + t * 2
      Ar = [UOp.stack(As_r.index((wm * WARP_M + rm * 16 + g) * stride + k0).load(),
                      As_r.index((wm * WARP_M + rm * 16 + g) * stride + k0 + 1).load(),
                      As_r.index((wm * WARP_M + rm * 16 + g + 8) * stride + k0).load(),
                      As_r.index((wm * WARP_M + rm * 16 + g + 8) * stride + k0 + 1).load()) for rm in range(RM)]
      Br = [UOp.stack(Bs_r.index((wn * WARP_N + rn * 8 + g) * stride + k0).load(),
                      Bs_r.index((wn * WARP_N + rn * 8 + g) * stride + k0 + 1).load()) for rn in range(RN)]
      for rm in range(RM):
        for rn in range(RN):
          cur_m[rm][rn] = UOp.wmma(Ar[rm], Br[rn], cur_m[rm][rn], (8, 16, 8), 32)
    acc_st = [acc[rm, rn, e].store(cur_m[rm][rn].index(e)) for rm in range(RM) for rn in range(RN) for e in range(4)]
    acc_final = acc.after(UOp.group(*acc_st).barrier().end(kt))

    out_fs = [o.reshape(B * H * Ntok * D) for o in outs]
    stores = []
    for rm in range(RM):
      mg0 = bm * BM + wm * WARP_M + rm * 16 + g
      mg1 = mg0 + 8
      for rn in range(RN):
        ng0 = bn * BN + wn * WARP_N + rn * 8 + t * 2
        part = ng0 // C if nparts > 1 else UOp.const(0, dtypes.int32)
        rem = ng0 % C if nparts > 1 else ng0
        hh = rem // D
        dd = rem % D
        b0 = bf.index(ng0.valid(ng0 < N) if N % BN != 0 else ng0).load()
        b1 = bf.index((ng0 + 1).valid((ng0 + 1) < N) if N % BN != 0 else (ng0 + 1)).load()
        for row_i, mg in enumerate([mg0, mg1]):
          bt = mg // Ntok if B > 1 else UOp.const(0, dtypes.int32)
          nt = mg % Ntok if B > 1 else mg
          v0 = (acc_final[rm, rn, row_i * 2] + b0).cast(dtypes.half)
          v1 = (acc_final[rm, rn, row_i * 2 + 1] + b1).cast(dtypes.half)
          dst0 = (bt * H + hh) * (Ntok * D) + nt * D + dd
          valid_mn = (mg < M) & (ng0 < N) if (M % BM != 0 or N % BN != 0) else UOp.const(True, dtypes.bool)
          if nparts == 1:
            u = UOp.range(2, 700 + rm * 64 + rn * 4 + row_i, AxisType.UPCAST)
            vv = (u < 1).where(v0, v1)
            stores.append(out_fs[0].index((dst0 + u).valid(valid_mn) if (M % BM != 0 or N % BN != 0) else (dst0 + u)).store(vv).end(u))
          else:
            for p_i in range(nparts):
              cond = valid_mn & part.eq(UOp.const(p_i, dtypes.int32))
              u = UOp.range(2, 700 + (rm * 64 + rn * 4 + row_i) * 4 + p_i, AxisType.UPCAST)
              vv = (u < 1).where(v0, v1)
              stores.append(out_fs[p_i].index((dst0 + u).valid(cond)).store(vv).end(u))
    return UOp.group(*stores).end(wm, wn, lane).end(bm, bn).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def wmma_proj_heads_f16(x:Tensor, w_nk_f16:Tensor, bias_f32:Tensor, H:int, nparts:int) -> tuple[Tensor, ...]:
  B, Ntok, C = x.shape
  D = C // H
  M, N, K = B * Ntok, nparts * C, C
  BM = 64
  BN = 64
  BK = 64 if (K >= 256 and K % 64 == 0) else 32
  outs = [Tensor.empty(B, H, Ntok, D, dtype=dtypes.half, device=x.device) for _ in range(nparts)]
  res = Tensor.custom_kernel(*outs, _contig(x.reshape(M, K)), _contig(w_nk_f16), _contig(bias_f32),
                             fxn=_rf_wmma_proj_heads_kernel(B, Ntok, H, D, nparts, BM, BN, BK, 2, 2))
  return tuple(res[:nparts])


# ---------------------------------------------------------------------------
# 5. NHWC Implicit-GEMM 3x3 stride-1 pad-1 WMMA Conv (for ConvX in C2f)
#    Reads NHWC fp32, casts to half in shared memory, accumulates fp32 -> NHWC fp32
# ---------------------------------------------------------------------------
@functools.cache
def _rf_wmma_conv3x3_kernel(B:int, H:int, W:int, CI:int, CO:int, BM:int, BN:int, BK:int, WM:int, WN:int, S:int) -> callable:
  M = B * H * W
  N = CO
  CT = (CI + BK - 1) // BK
  KT = 9 * CT
  TILES_PER = (KT + S - 1) // S if S > 1 else KT
  THREADS = WM * WN * 32
  WARP_M, WARP_N = BM // WM, BN // WN
  RM, RN, KS = WARP_M // 16, WARP_N // 8, BK // 8
  VEC = 4 if (BK % 4 == 0 and CI % 4 == 0 and (BM * BK) % (THREADS * 4) == 0 and (BN * BK) % (THREADS * 4) == 0) else 1
  stride = BK + 8
  kname = f"rf_c3x3_{B}_{H}x{W}_{CI}_{CO}_{BM}x{BN}x{BK}_sk{S}"

  def kernel(Y:UOp, X:UOp, Wt:UOp) -> UOp:
    bm = UOp.range((M + BM - 1) // BM, 0, AxisType.GLOBAL)
    bn = UOp.range((N + BN - 1) // BN, 1, AxisType.GLOBAL)
    ks_blk = UOp.range(S, 2, AxisType.GLOBAL) if S > 1 else None
    wm = UOp.range(WM, 3, AxisType.LOCAL)
    wn = UOp.range(WN, 4, AxisType.LOCAL)
    lane = UOp.range(32, -1, AxisType.WARP)
    tid = (wm * WN + wn) * 32 + lane

    Xf = X.reshape(B * H * W * CI)
    Wf = Wt.reshape(CO * 9 * CI)
    As = UOp.placeholder((BM * stride,), dtypes.half, slot=0, addrspace=AddrSpace.LOCAL)
    Bs = UOp.placeholder((BN * stride,), dtypes.half, slot=1, addrspace=AddrSpace.LOCAL)
    acc = UOp.placeholder((RM, RN, 4), dtypes.float, slot=2, addrspace=AddrSpace.REG)
    acc = acc.after(acc.store(acc.zeros_like(buffer=False)))

    cpr = BK // VEC
    na = (BM * BK) // (THREADS * VEC)
    nb = (BN * BK) // (THREADS * VEC)
    HW = H * W
    a_meta = []
    for s in range(na):
      l = s * THREADS + tid
      mi, kc_in = l // cpr, (l % cpr) * VEC
      mg = bm * BM + mi
      bt = mg // HW if B > 1 else UOp.const(0, dtypes.int32)
      rem = mg % HW if B > 1 else mg
      oh, ow = rem // W, rem % W
      a_meta.append((mi, kc_in, mg, bt, oh, ow))
    b_meta = []
    for s in range(nb):
      l = s * THREADS + tid
      ni, kc_in = l // cpr, (l % cpr) * VEC
      ng = bn * BN + ni
      b_meta.append((ni, kc_in, ng))

    g, t = lane // 4, lane % 4
    kt = UOp.range(TILES_PER, 100)
    kt_g = (ks_blk * TILES_PER + kt) if S > 1 else kt
    rs_idx = kt_g // CT if CT > 1 else kt_g
    ct_idx = kt_g % CT if CT > 1 else UOp.const(0, dtypes.int32)
    r_idx = rs_idx // 3
    s_idx = rs_idx % 3
    in_kt = (kt_g < KT) if (S > 1 and KT % S != 0) else None

    a_st, b_st = [], []
    for idx_s, (mi, kc_in, mg, bt, oh, ow) in enumerate(a_meta):
      ih = oh - 1 + r_idx
      iw = ow - 1 + s_idx
      kc = ct_idx * BK + kc_in
      valid = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
      if M % BM != 0: valid = valid & (mg < M)
      if CI % BK != 0: valid = valid & (kc < CI)
      if in_kt is not None: valid = valid & in_kt
      base_x = ((bt * H + ih) * W + iw) * CI + kc
      u = UOp.range(VEC, 200 + idx_s, AxisType.UPCAST)
      val = Xf.index((base_x + u).valid(valid)).load().cast(dtypes.half)
      a_st.append(As.index(mi * stride + kc_in + u).store(val).end(u))
    for idx_s, (ni, kc_in, ng) in enumerate(b_meta):
      kc = ct_idx * BK + kc_in
      valid = UOp.const(True, dtypes.bool)
      need_v = False
      if N % BN != 0: valid = valid & (ng < N); need_v = True
      if CI % BK != 0: valid = valid & (kc < CI); need_v = True
      if in_kt is not None: valid = valid & in_kt; need_v = True
      base_w = (ng * 9 + rs_idx) * CI + kc
      u = UOp.range(VEC, 300 + idx_s, AxisType.UPCAST)
      idx = (base_w + u).valid(valid) if need_v else (base_w + u)
      val = Wf.index(idx).load()
      b_st.append(Bs.index(ni * stride + kc_in + u).store(val).end(u))

    bar = UOp.barrier(UOp.group(*a_st), UOp.group(*b_st))
    As_r, Bs_r = As.after(bar), Bs.after(bar)
    cur_m = [[UOp.stack(*[acc.after(kt)[rm, rn, e] for e in range(4)]) for rn in range(RN)] for rm in range(RM)]
    for ks_i in range(KS):
      k0 = ks_i * 8 + t * 2
      Ar = [UOp.stack(As_r.index((wm * WARP_M + rm * 16 + g) * stride + k0).load(),
                      As_r.index((wm * WARP_M + rm * 16 + g) * stride + k0 + 1).load(),
                      As_r.index((wm * WARP_M + rm * 16 + g + 8) * stride + k0).load(),
                      As_r.index((wm * WARP_M + rm * 16 + g + 8) * stride + k0 + 1).load()) for rm in range(RM)]
      Br = [UOp.stack(Bs_r.index((wn * WARP_N + rn * 8 + g) * stride + k0).load(),
                      Bs_r.index((wn * WARP_N + rn * 8 + g) * stride + k0 + 1).load()) for rn in range(RN)]
      for rm in range(RM):
        for rn in range(RN):
          cur_m[rm][rn] = UOp.wmma(Ar[rm], Br[rn], cur_m[rm][rn], (8, 16, 8), 32)
    acc_st = [acc[rm, rn, e].store(cur_m[rm][rn].index(e)) for rm in range(RM) for rn in range(RN) for e in range(4)]
    acc_final = acc.after(UOp.group(*acc_st).barrier().end(kt))

    Yf = Y.reshape(S * M * N) if S > 1 else Y.reshape(M * N)
    y_off = ks_blk * (M * N) if S > 1 else 0
    c_stores = []
    for rm in range(RM):
      mg0 = bm * BM + wm * WARP_M + rm * 16 + g
      mg1 = mg0 + 8
      for rn in range(RN):
        ng0 = bn * BN + wn * WARP_N + rn * 8 + t * 2
        for row_i, mg in enumerate([mg0, mg1]):
          v0 = acc_final[rm, rn, row_i * 2]
          v1 = acc_final[rm, rn, row_i * 2 + 1]
          idx = y_off + mg * N + ng0
          u = UOp.range(2, 700 + rm * 64 + rn * 4 + row_i, AxisType.UPCAST)
          vv = (u < 1).where(v0, v1)
          valid = (mg < M) & (ng0 < N) if (M % BM != 0 or N % BN != 0) else None
          c_stores.append(Yf.index((idx + u).valid(valid) if valid is not None else (idx + u)).store(vv).end(u))
    if S > 1:
      sink = UOp.group(*c_stores).end(wm, wn, lane).end(ks_blk, bn, bm)
    else:
      sink = UOp.group(*c_stores).end(wm, wn, lane).end(bm, bn)
    return sink.sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def wmma_conv3x3_nhwc(x_nhwc:Tensor, w_ohwi_f16:Tensor) -> Tensor:
  B, H, W, CI = x_nhwc.shape
  CO = w_ohwi_f16.shape[0]
  M, N = B * H * W, CO
  BM, BN, WM, WN = 64, 64, 2, 2
  BK = 64 if (CI >= 128 and CI % 64 == 0) else 32
  CT = (CI + BK - 1) // BK
  KT = 9 * CT
  blocks = ((M + BM - 1) // BM) * ((N + BN - 1) // BN)
  S = 2 if (blocks < 30 and KT >= 18) else 1
  if S == 1:
    out = Tensor.empty(B, H, W, CO, dtype=dtypes.float, device=x_nhwc.device)
    return Tensor.custom_kernel(out, _contig(x_nhwc), _contig(w_ohwi_f16),
                                fxn=_rf_wmma_conv3x3_kernel(B, H, W, CI, CO, BM, BN, BK, WM, WN, 1))[0]
  part = Tensor.empty(S, M, CO, dtype=dtypes.float, device=x_nhwc.device)
  p = Tensor.custom_kernel(part, _contig(x_nhwc), _contig(w_ohwi_f16),
                           fxn=_rf_wmma_conv3x3_kernel(B, H, W, CI, CO, BM, BN, BK, WM, WN, S))[0]
  out = Tensor.empty(B, H, W, CO, dtype=dtypes.float, device=x_nhwc.device)
  return Tensor.custom_kernel(out, p, fxn=_sk_reduce_kernel(M, CO, S, False, None, False, False, False))[0]


# ---------------------------------------------------------------------------
# 6. NHWC Channel Concat & Split2 (fp32) for C2f projector
# ---------------------------------------------------------------------------
@functools.cache
def _nhwc_cat_f32_kernel(HW:int, cs:tuple[int, ...]) -> callable:
  CTOT = sum(cs)
  VEC = 4 if all(c % 4 == 0 for c in cs) else 1
  CV = CTOT // VEC
  TOTAL = HW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  offs = []
  cur = 0
  for c in cs:
    offs.append((cur // VEC, (cur + c) // VEC, c))
    cur += c
  kname = f"rf_cat_{HW}_" + "_".join(map(str, cs))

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
    val = UOp.const(0.0, dtypes.float32)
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


def nhwc_cat_f32(xs:list[Tensor]) -> Tensor:
  B, H, W, _ = xs[0].shape
  cs = tuple(x.shape[3] for x in xs)
  out = Tensor.empty(B, H, W, sum(cs), dtype=dtypes.float32, device=xs[0].device)
  return Tensor.custom_kernel(out, *[_contig(x) for x in xs], fxn=_nhwc_cat_f32_kernel(B * H * W, cs))[0]


@functools.cache
def _nhwc_split2_f32_kernel(HW:int, half_c:int) -> callable:
  VEC = 4 if half_c % 4 == 0 else 1
  CV = half_c // VEC
  TOTAL = HW * CV
  THREADS = 128
  BLOCKS = (TOTAL + THREADS - 1) // THREADS
  kname = f"rf_split2_{HW}_{half_c}"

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
    st = UOp.group(Y0f.index(y.valid(valid_t) if valid_t is not None else y).store(v0),
                   Y1f.index(y.valid(valid_t) if valid_t is not None else y).store(v1))
    if VEC > 1: st = st.end(u)
    return st.end(tid).end(blk).sink(arg=KernelInfo(name=kname, opts_to_apply=())).simplify()
  return kernel


def nhwc_split2_f32(x:Tensor) -> tuple[Tensor, Tensor]:
  B, H, W, C = x.shape
  half_c = C // 2
  y0 = Tensor.empty(B, H, W, half_c, dtype=dtypes.float32, device=x.device)
  y1 = Tensor.empty(B, H, W, half_c, dtype=dtypes.float32, device=x.device)
  o0, o1, _ = Tensor.custom_kernel(y0, y1, _contig(x), fxn=_nhwc_split2_f32_kernel(B * H * W, half_c))
  return o0, o1
