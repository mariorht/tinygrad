"""Tiny optional C/OpenMP kernel library for the RF-DETR CPU fast path.

On first use the C source below is compiled with the system compiler into a
cache directory and loaded via ctypes.  When no compiler is available the
caller falls back to the vectorized NumPy implementation.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile

_C_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <immintrin.h>
#include <omp.h>

static inline float gelu_exact(float x) {
  const float one = 1.0f;
  float z = x * 0.70710678118654752440f;
  float s = z < 0.0f ? -1.0f : 1.0f;
  float t = one / (one + 0.3275911f * s * z);
  float poly = 1.061405429f;
  poly = poly * t - 1.453152027f;
  poly = poly * t + 1.421413741f;
  poly = poly * t - 0.284496736f;
  poly = poly * t + 0.254829592f;
  float erf = s * (one - t * poly * expf(-(z * z)));
  return x * 0.5f * (one + erf);
}

static inline float silu_exact(float x) {
  return x / (1.0f + expf(-x));
}

#define DEF_UNARY(NAME, FN) \
void NAME(float *out, long n) { \
  _Pragma("omp parallel for schedule(static) if(n >= 32768)") \
  for (long i = 0; i < n; i++) out[i] = FN(out[i]); \
}

#define DEF_BIAS(NAME, FN) \
void NAME(float *out, const float *bias, long rows, int N) { \
  _Pragma("omp parallel for schedule(static)") \
  for (long r = 0; r < rows; r++) { \
    float *o = out + r * N; \
    const float *b = bias; \
    for (int i = 0; i < N; i++) o[i] = FN(o[i] + b[i]); \
  } \
}

#define DEF_BIAS_RES(NAME, FN) \
void NAME(float *out, const float *bias, const float *res, long rows, int N) { \
  _Pragma("omp parallel for schedule(static)") \
  for (long r = 0; r < rows; r++) { \
    float *o = out + r * N; \
    const float *b = bias; \
    const float *q = res + r * N; \
    for (int i = 0; i < N; i++) o[i] = FN(o[i] + b[i]) + q[i]; \
  } \
}

void gelu_inplace(float *out, long n) {
  _Pragma("omp parallel for schedule(static) if(n >= 32768)")
  for (long i = 0; i < n; i++) out[i] = gelu_exact(out[i]);
}

void silu_inplace(float *out, long n) {
  _Pragma("omp parallel for schedule(static) if(n >= 32768)")
  for (long i = 0; i < n; i++) out[i] = silu_exact(out[i]);
}

void relu_inplace(float *out, long n) {
  _Pragma("omp parallel for schedule(static) if(n >= 32768)")
  for (long i = 0; i < n; i++) { float v = out[i]; out[i] = v > 0.0f ? v : 0.0f; }
}

void res_add(float *out, const float *res, long n) {
  _Pragma("omp parallel for schedule(static) if(n >= 32768)")
  for (long i = 0; i < n; i++) out[i] += res[i];
}

void bias_add(float *out, const float *bias, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    for (int i = 0; i < N; i++) o[i] += b[i];
  }
}

void bias_add_res(float *out, const float *bias, const float *res, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    const float *q = res + r * N;
    for (int i = 0; i < N; i++) o[i] += b[i] + q[i];
  }
}

void gelu_bias(float *out, const float *bias, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    for (int i = 0; i < N; i++) o[i] = gelu_exact(o[i] + b[i]);
  }
}

void gelu_bias_res(float *out, const float *bias, const float *res, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    const float *q = res + r * N;
    for (int i = 0; i < N; i++) o[i] = gelu_exact(o[i] + b[i]) + q[i];
  }
}

void relu_bias(float *out, const float *bias, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    for (int i = 0; i < N; i++) { float v = o[i] + b[i]; o[i] = v > 0.0f ? v : 0.0f; }
  }
}

void relu_bias_res(float *out, const float *bias, const float *res, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    const float *q = res + r * N;
    for (int i = 0; i < N; i++) { float v = o[i] + b[i]; o[i] = (v > 0.0f ? v : 0.0f) + q[i]; }
  }
}

void silu_bias(float *out, const float *bias, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    for (int i = 0; i < N; i++) o[i] = silu_exact(o[i] + b[i]);
  }
}

void silu_bias_res(float *out, const float *bias, const float *res, long rows, int N) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    float *o = out + r * N;
    const float *b = bias;
    const float *q = res + r * N;
    for (int i = 0; i < N; i++) o[i] = silu_exact(o[i] + b[i]) + q[i];
  }
}

void softmax_inplace(float *z, long rows, int cols, float scale) {
  if (scale == 1.0f) {
    _Pragma("omp parallel for schedule(static) if(rows * (long)cols >= 16384)")
    for (long r = 0; r < rows; r++) {
      float *row = z + r * cols;
      float mx = -INFINITY;
      for (int i = 0; i < cols; i++) { float v = row[i]; if (v > mx) mx = v; }
      float sum = 0.0f;
      for (int i = 0; i < cols; i++) {
        float e = expf(row[i] - mx);
        row[i] = e;
        sum += e;
      }
      float inv = 1.0f / sum;
      for (int i = 0; i < cols; i++) row[i] *= inv;
    }
  } else {
    _Pragma("omp parallel for schedule(static) if(rows * (long)cols >= 16384)")
    for (long r = 0; r < rows; r++) {
      float *row = z + r * cols;
      float mx = -INFINITY;
      for (int i = 0; i < cols; i++) {
        float v = row[i] * scale;
        row[i] = v;
        if (v > mx) mx = v;
      }
      float sum = 0.0f;
      for (int i = 0; i < cols; i++) {
        float e = expf(row[i] - mx);
        row[i] = e;
        sum += e;
      }
      float inv = 1.0f / sum;
      for (int i = 0; i < cols; i++) row[i] *= inv;
    }
  }
}

void layernorm_f32(const float *x, const float *w, const float *b, float *out,
                   long rows, int N, float eps) {
  _Pragma("omp parallel for schedule(static) if(rows * (long)N >= 32768)")
  for (long r = 0; r < rows; r++) {
    const float *xr = x + r * N;
    float *o = out + r * N;
    float sum = 0.0f;
    for (int i = 0; i < N; i++) sum += xr[i];
    float mean = sum / (float)N;
    float var = 0.0f;
    for (int i = 0; i < N; i++) { float d = xr[i] - mean; var += d * d; }
    float inv = 1.0f / sqrtf(var / (float)N + eps);
    for (int i = 0; i < N; i++) o[i] = (xr[i] - mean) * inv * w[i] + b[i];
  }
}

void split_qkv(const float *qkv, const float *bias, float *q, float *k, float *v,
               long batch, long N, int H, int D) {
  const long C = (long)H * D;
  _Pragma("omp parallel for schedule(static) if(batch * N * C >= 32768)")
  for (long bh = 0; bh < batch * H; bh++) {
    long b = bh / H;
    int h = (int)(bh % H);
    const float *bq = bias + h * D;
    const float *bk = bias + C + h * D;
    const float *bv = bias + 2 * C + h * D;
    for (long n = 0; n < N; n++) {
      const float *src = qkv + ((b * N + n) * 3 * C) + h * D;
      long dst = ((b * H + h) * N + n) * D;
      for (int d = 0; d < D; d++) {
        q[dst + d] = src[d] + bq[d];
        k[dst + d] = src[C + d] + bk[d];
        v[dst + d] = src[2 * C + d] + bv[d];
      }
    }
  }
}


void split_qkv_mha(const float *yqk, const float *yv, const float *bqk, const float *bv,
                   float *q, float *k, float *v, long batch, long N, int H, int D) {
  const long C = (long)H * D;
  _Pragma("omp parallel for schedule(static) if(batch * N * C >= 32768)")
  for (long bh = 0; bh < batch * H; bh++) {
    long b = bh / H;
    int h = (int)(bh % H);
    const float *bq = bqk + h * D;
    const float *bk = bqk + C + h * D;
    const float *bvv = bv + h * D;
    for (long n = 0; n < N; n++) {
      const float *src_qk = yqk + ((b * N + n) * 2 * C) + h * D;
      const float *src_v = yv + ((b * N + n) * C) + h * D;
      long dst = ((b * H + h) * N + n) * D;
      for (int d = 0; d < D; d++) {
        q[dst + d] = src_qk[d] + bq[d];
        k[dst + d] = src_qk[C + d] + bk[d];
        v[dst + d] = src_v[d] + bvv[d];
      }
    }
  }
}

void merge_heads(const float *x, float *out, long batch, long N, int H, int D) {
  const long C = (long)H * D;
  _Pragma("omp parallel for schedule(static) if(batch * N * C >= 32768)")
  for (long bn = 0; bn < batch * N; bn++) {
    long b = bn / N;
    long n = bn % N;
    float *dst = out + (b * N + n) * C;
    for (int h = 0; h < H; h++) {
      const float *src = x + ((b * H + h) * N + n) * D;
      for (int d = 0; d < D; d++) dst[h * D + d] = src[d];
    }
  }
}


void deform_sample_f32(const float *value, const float *grids, const float *aw, float *out,
                       int B, int Lq, int H, int hd, int h, int w, int np_) {
  const int C = H * hd;
  const long total_q = (long)B * Lq;
  #pragma omp parallel for schedule(static) if(total_q >= 16)
  for (long bq = 0; bq < total_q; bq++) {
    int b = (int)(bq / Lq);
    int q = (int)(bq % Lq);
    float *o = out + bq * C;
    for (int c = 0; c < C; c++) o[c] = 0.0f;
    for (int hh = 0; hh < H; hh++) {
      float *oh = o + hh * hd;
      for (int p = 0; p < np_; p++) {
        long gp = (((long)bq * H + hh) * np_ + p);
        const float *g = grids + gp * 2;
        float gx = g[0], gy = g[1];
        if (!isfinite(gx) || !isfinite(gy)) continue;
        float weight = aw[gp];
        float ix = ((gx + 1.0f) * (float)w - 1.0f) * 0.5f;
        float iy = ((gy + 1.0f) * (float)h - 1.0f) * 0.5f;
        float ix0f = floorf(ix), iy0f = floorf(iy);
        float wx1 = ix - ix0f, wy1 = iy - iy0f;
        float wx0 = 1.0f - wx1, wy0 = 1.0f - wy1;
        int ix0 = (int)ix0f, iy0 = (int)iy0f;
        for (int dy = 0; dy < 2; dy++) {
          int yc = iy0 + dy;
          if (yc < 0 || yc >= h) continue;
          float wy = dy ? wy1 : wy0;
          for (int dx = 0; dx < 2; dx++) {
            int xc = ix0 + dx;
            if (xc < 0 || xc >= w) continue;
            float wt = weight * wy * (dx ? wx1 : wx0);
            const float *vp = value + ((((long)b * h + yc) * w + xc) * C) + hh * hd;
            for (int d = 0; d < hd; d++) oh[d] += wt * vp[d];
          }
        }
      }
    }
  }
}

void im2col_3x3_nhwc(const float *x, float *col, int B, int H, int W, int C) {
  const long K = 9L * C;
  const long total = (long)B * H * W;
  #pragma omp parallel for schedule(static) if(total * K >= 32768)
  for (long p = 0; p < total; p++) {
    int b = (int)(p / ((long)H * W));
    int rem = (int)(p % ((long)H * W));
    int y = rem / W, xx = rem % W;
    float *dst = col + p * K;
    for (int kh = 0; kh < 3; kh++) {
      int yy = y + kh - 1;
      for (int kw = 0; kw < 3; kw++) {
        int xxx = xx + kw - 1;
        float *d = dst + (long)(kh * 3 + kw) * C;
        if (yy >= 0 && yy < H && xxx >= 0 && xxx < W) {
          const float *src = x + ((((long)b * H + yy) * W + xxx) * C);
          memcpy(d, src, (size_t)C * sizeof(float));
        } else {
          memset(d, 0, (size_t)C * sizeof(float));
        }
      }
    }
  }
}


/* ---------------- Fused multi-head self-attention (AVX2 + OpenMP) ---------------- */
#define ATTN_BQ 12
#define ATTN_BK 608
#define ATTN_ACC_STRIDE 64

static inline float attn_hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

static inline __m256 attn_exp256(__m256 x) {
  const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
  const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
  x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.6931471805599453f), x);
  __m256 p = _mm256_set1_ps(1.0f / 720.0f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  __m256i ni = _mm256_cvtps_epi32(fx);
  ni = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
  return _mm256_mul_ps(p, _mm256_castsi256_ps(ni));
}

static inline __m256 attn_rcp256(__m256 x) {
  __m256 r = _mm256_rcp_ps(x);
  return _mm256_mul_ps(r, _mm256_fnmadd_ps(x, r, _mm256_set1_ps(2.0f)));
}

/* S[i0..i0+5, 0..nk16) = Qblk[12 x 64] @ Kt^T; Kt layout (D, Np), padded columns zero. */
static void attn_qk_tile(const float *Qblk, const float *Kt_tile, int Np, int qb, int bk, int D, float *S, int sstride) {
  int nk16 = (bk + 15) & ~15;
  for (int i0 = 0; i0 < qb; i0 += 6) {
    const float *q0 = Qblk + (i0 + 0) * 64, *q1 = Qblk + (i0 + 1) * 64;
    const float *q2 = Qblk + (i0 + 2) * 64, *q3 = Qblk + (i0 + 3) * 64;
    const float *q4 = Qblk + (i0 + 4) * 64, *q5 = Qblk + (i0 + 5) * 64;
    for (int jv = 0; jv < nk16; jv += 16) {
      __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00;
      __m256 c20 = c00, c21 = c00, c30 = c00, c31 = c00;
      __m256 c40 = c00, c41 = c00, c50 = c00, c51 = c00;
      const float *kp = Kt_tile + jv;
      for (int d = 0; d < D; d++) {
        __m256 k0 = _mm256_loadu_ps(kp);
        __m256 k1 = _mm256_loadu_ps(kp + 8);
        __m256 qv;
        qv = _mm256_broadcast_ss(q0 + d); c00 = _mm256_fmadd_ps(qv, k0, c00); c01 = _mm256_fmadd_ps(qv, k1, c01);
        qv = _mm256_broadcast_ss(q1 + d); c10 = _mm256_fmadd_ps(qv, k0, c10); c11 = _mm256_fmadd_ps(qv, k1, c11);
        qv = _mm256_broadcast_ss(q2 + d); c20 = _mm256_fmadd_ps(qv, k0, c20); c21 = _mm256_fmadd_ps(qv, k1, c21);
        qv = _mm256_broadcast_ss(q3 + d); c30 = _mm256_fmadd_ps(qv, k0, c30); c31 = _mm256_fmadd_ps(qv, k1, c31);
        qv = _mm256_broadcast_ss(q4 + d); c40 = _mm256_fmadd_ps(qv, k0, c40); c41 = _mm256_fmadd_ps(qv, k1, c41);
        qv = _mm256_broadcast_ss(q5 + d); c50 = _mm256_fmadd_ps(qv, k0, c50); c51 = _mm256_fmadd_ps(qv, k1, c51);
        kp += Np;
      }
      float *s0 = S + (i0 + 0) * sstride + jv, *s1 = S + (i0 + 1) * sstride + jv;
      float *s2 = S + (i0 + 2) * sstride + jv, *s3 = S + (i0 + 3) * sstride + jv;
      float *s4 = S + (i0 + 4) * sstride + jv, *s5 = S + (i0 + 5) * sstride + jv;
      _mm256_storeu_ps(s0, c00); _mm256_storeu_ps(s0 + 8, c01);
      _mm256_storeu_ps(s1, c10); _mm256_storeu_ps(s1 + 8, c11);
      _mm256_storeu_ps(s2, c20); _mm256_storeu_ps(s2 + 8, c21);
      _mm256_storeu_ps(s3, c30); _mm256_storeu_ps(s3 + 8, c31);
      _mm256_storeu_ps(s4, c40); _mm256_storeu_ps(s4 + 8, c41);
      _mm256_storeu_ps(s5, c50); _mm256_storeu_ps(s5 + 8, c51);
    }
  }
}

/* acc[i0..i0+5, :] += S[i0..i0+5, 0..bk) @ Vt[0..bk, D] */
static void attn_pv_tile(const float *S, int sstride, const float *Vt, int vstride, int bk, int D, int qb, float *acc) {
  for (int i0 = 0; i0 < qb; i0 += 6) {
    const float *p0 = S + (i0 + 0) * sstride, *p1 = S + (i0 + 1) * sstride;
    const float *p2 = S + (i0 + 2) * sstride, *p3 = S + (i0 + 3) * sstride;
    const float *p4 = S + (i0 + 4) * sstride, *p5 = S + (i0 + 5) * sstride;
    for (int c0 = 0; c0 < D; c0 += 16) {
      float *a0 = acc + (i0 + 0) * ATTN_ACC_STRIDE + c0;
      float *a1 = acc + (i0 + 1) * ATTN_ACC_STRIDE + c0;
      float *a2 = acc + (i0 + 2) * ATTN_ACC_STRIDE + c0;
      float *a3 = acc + (i0 + 3) * ATTN_ACC_STRIDE + c0;
      float *a4 = acc + (i0 + 4) * ATTN_ACC_STRIDE + c0;
      float *a5 = acc + (i0 + 5) * ATTN_ACC_STRIDE + c0;
      __m256 c00 = _mm256_load_ps(a0), c01 = _mm256_load_ps(a0 + 8);
      __m256 c10 = _mm256_load_ps(a1), c11 = _mm256_load_ps(a1 + 8);
      __m256 c20 = _mm256_load_ps(a2), c21 = _mm256_load_ps(a2 + 8);
      __m256 c30 = _mm256_load_ps(a3), c31 = _mm256_load_ps(a3 + 8);
      __m256 c40 = _mm256_load_ps(a4), c41 = _mm256_load_ps(a4 + 8);
      __m256 c50 = _mm256_load_ps(a5), c51 = _mm256_load_ps(a5 + 8);
      const float *vp = Vt + c0;
      for (int j = 0; j < bk; j++) {
        __m256 v0 = _mm256_loadu_ps(vp);
        __m256 v1 = _mm256_loadu_ps(vp + 8);
        __m256 pv;
        pv = _mm256_broadcast_ss(p0 + j); c00 = _mm256_fmadd_ps(pv, v0, c00); c01 = _mm256_fmadd_ps(pv, v1, c01);
        pv = _mm256_broadcast_ss(p1 + j); c10 = _mm256_fmadd_ps(pv, v0, c10); c11 = _mm256_fmadd_ps(pv, v1, c11);
        pv = _mm256_broadcast_ss(p2 + j); c20 = _mm256_fmadd_ps(pv, v0, c20); c21 = _mm256_fmadd_ps(pv, v1, c21);
        pv = _mm256_broadcast_ss(p3 + j); c30 = _mm256_fmadd_ps(pv, v0, c30); c31 = _mm256_fmadd_ps(pv, v1, c31);
        pv = _mm256_broadcast_ss(p4 + j); c40 = _mm256_fmadd_ps(pv, v0, c40); c41 = _mm256_fmadd_ps(pv, v1, c41);
        pv = _mm256_broadcast_ss(p5 + j); c50 = _mm256_fmadd_ps(pv, v0, c50); c51 = _mm256_fmadd_ps(pv, v1, c51);
        vp += vstride;
      }
      _mm256_store_ps(a0, c00); _mm256_store_ps(a0 + 8, c01);
      _mm256_store_ps(a1, c10); _mm256_store_ps(a1 + 8, c11);
      _mm256_store_ps(a2, c20); _mm256_store_ps(a2 + 8, c21);
      _mm256_store_ps(a3, c30); _mm256_store_ps(a3 + 8, c31);
      _mm256_store_ps(a4, c40); _mm256_store_ps(a4 + 8, c41);
      _mm256_store_ps(a5, c50); _mm256_store_ps(a5 + 8, c51);
    }
  }
}

static inline void attn_softmax_update(float *Srow, int bk, float *acc, int D,
                                       float *m_run, float *s_run) {
  float mx = -INFINITY;
  int j = 0;
  for (; j + 8 <= bk; j += 8) {
    __m256 v = _mm256_loadu_ps(Srow + j);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    float t = _mm_cvtss_f32(m);
    if (t > mx) mx = t;
  }
  for (; j < bk; j++) if (Srow[j] > mx) mx = Srow[j];
  float new_m = mx > *m_run ? mx : *m_run;
  float alpha = (*m_run == -INFINITY) ? 0.0f : expf(*m_run - new_m);
  if (alpha != 1.0f) {
    __m256 av = _mm256_set1_ps(alpha);
    for (int c = 0; c < D; c += 8) {
      _mm256_store_ps(acc + c, _mm256_mul_ps(_mm256_load_ps(acc + c), av));
    }
  }
  __m256 vnew = _mm256_set1_ps(new_m);
  __m256 sumv = _mm256_setzero_ps();
  j = 0;
  for (; j + 8 <= bk; j += 8) {
    __m256 v = _mm256_sub_ps(_mm256_loadu_ps(Srow + j), vnew);
    __m256 e = attn_exp256(v);
    _mm256_storeu_ps(Srow + j, e);
    sumv = _mm256_add_ps(sumv, e);
  }
  float sum = attn_hsum256(sumv);
  for (; j < bk; j++) { float e = expf(Srow[j] - new_m); Srow[j] = e; sum += e; }
  *s_run = (*s_run) * alpha + sum;
  *m_run = new_m;
}

void fused_attention_qkv(const float *qkv, const float *bias, float *out, float *ws,
                         int batch, int N, int C, int H, int D, float scale) {
  const int BH = batch * H;
  const int Np = (N + 15) & ~15;
  const long Kstride = (long)D * Np;
  const long Vstride = (long)N * D;
  float *Kws = ws;
  float *Vws = ws + (long)BH * Kstride;
  const int njb = (N + 7) / 8;
  #pragma omp parallel for schedule(static) collapse(2) if((long)BH * N * D >= 32768)
  for (int bh = 0; bh < BH; bh++) {
    for (int jb = 0; jb < njb; jb++) {
      int j0 = jb * 8;
      int nj = N - j0; if (nj > 8) nj = 8;
      int b = bh / H, h = bh % H;
      const float *bk = bias + C + h * D;
      const float *bv = bias + 2 * C + h * D;
      float *kw = Kws + (long)bh * Kstride;
      float *vw = Vws + (long)bh * Vstride;
      for (int c = 0; c < D; c += 8) {
        float tmp[8][8];
        for (int r = 0; r < nj; r++) {
          const float *src = qkv + (((long)b * N + j0 + r) * 3 * C) + C + h * D + c;
          _mm256_storeu_ps(&tmp[r][0], _mm256_add_ps(_mm256_loadu_ps(src), _mm256_loadu_ps(bk + c)));
        }
        for (int lane = 0; lane < 8; lane++) {
          float *dst = kw + (long)(c + lane) * Np + j0;
          for (int r = 0; r < nj; r++) dst[r] = tmp[r][lane];
        }
      }
      for (int r = 0; r < nj; r++) {
        const float *src = qkv + (((long)b * N + j0 + r) * 3 * C) + 2 * C + h * D;
        float *vd = vw + (long)(j0 + r) * D;
        for (int c = 0; c < D; c += 8)
          _mm256_storeu_ps(vd + c, _mm256_add_ps(_mm256_loadu_ps(src + c), _mm256_loadu_ps(bv + c)));
      }
    }
  }
  for (int j = N; j < Np; j++)
    for (int bh = 0; bh < BH; bh++)
      for (int c = 0; c < D; c++) Kws[(long)bh * Kstride + (long)c * Np + j] = 0.0f;
  const int Npad = (N + 15) & ~15;
  const int sstride = Npad < ATTN_BK ? Npad : ATTN_BK;
  const int tasks_per_head = (N + ATTN_BQ - 1) / ATTN_BQ;
  const int total_tasks = BH * tasks_per_head;
  #pragma omp parallel for schedule(static) if(total_tasks > 1)
  for (int task = 0; task < total_tasks; task++) {
    int bh = task / tasks_per_head;
    int qb_idx = task % tasks_per_head;
    int b = bh / H, h = bh % H;
    int i0 = qb_idx * ATTN_BQ;
    int bq = N - i0; if (bq > ATTN_BQ) bq = ATTN_BQ;
    float Qblk[ATTN_BQ * 64] __attribute__((aligned(64)));
    float acc[ATTN_BQ * ATTN_ACC_STRIDE] __attribute__((aligned(64)));
    float S[ATTN_BQ * ATTN_BK] __attribute__((aligned(64)));
    float m_run[ATTN_BQ], s_run[ATTN_BQ];
    const float *qbi = bias + h * D;
    for (int r = 0; r < ATTN_BQ; r++) {
      float *qd = Qblk + r * 64;
      if (r < bq) {
        const float *qsrc = qkv + (((long)b * N + i0 + r) * 3 * C) + h * D;
        for (int c = 0; c < D; c += 8) {
          __m256 v = _mm256_add_ps(_mm256_loadu_ps(qsrc + c), _mm256_loadu_ps(qbi + c));
          _mm256_store_ps(qd + c, _mm256_mul_ps(v, _mm256_set1_ps(scale)));
        }
      } else {
        for (int c = 0; c < D; c += 8) _mm256_store_ps(qd + c, _mm256_setzero_ps());
      }
      float *ar = acc + r * ATTN_ACC_STRIDE;
      for (int c = 0; c < D; c += 8) _mm256_store_ps(ar + c, _mm256_setzero_ps());
      m_run[r] = -INFINITY; s_run[r] = 0.0f;
    }
    const float *kw = Kws + (long)bh * Kstride;
    const float *vw = Vws + (long)bh * Vstride;
    for (int j0 = 0; j0 < N; j0 += ATTN_BK) {
      int bk = N - j0; if (bk > ATTN_BK) bk = ATTN_BK;
      attn_qk_tile(Qblk, kw + j0, Np, bq, bk, D, S, sstride);
      for (int r = 0; r < bq; r++)
        attn_softmax_update(S + r * sstride, bk, acc + r * ATTN_ACC_STRIDE, D, &m_run[r], &s_run[r]);
      attn_pv_tile(S, sstride, vw + (long)j0 * D, D, bk, D, bq, acc);
    }
    for (int r = 0; r < bq; r++) {
      float inv = 1.0f / s_run[r];
      __m256 iv = _mm256_set1_ps(inv);
      float *dst = out + (((long)b * N + i0 + r) * C) + h * D;
      float *ar = acc + r * ATTN_ACC_STRIDE;
      for (int c = 0; c < D; c += 8)
        _mm256_storeu_ps(dst + c, _mm256_mul_ps(_mm256_load_ps(ar + c), iv));
    }
  }
}


/* ---------------- Custom AVX2/OpenMP SGEMM with fused epilogue ---------------- */
static inline __m256 gemm_act_vec(__m256 x, int act) {
  const __m256 zero = _mm256_setzero_ps();
  if (act == 1) {  /* exact GELU (same polynomial as gelu_exact) */
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(0.7071067811865475f));
    __m256 neg = _mm256_cmp_ps(z, zero, _CMP_LT_OQ);
    __m256 s = _mm256_blendv_ps(one, _mm256_set1_ps(-1.0f), neg);
    __m256 t = attn_rcp256(_mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), _mm256_mul_ps(s, z), one));
    __m256 poly = _mm256_set1_ps(1.061405429f);
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453152027f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421413741f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284496736f));
    poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254829592f));
    __m256 ex = attn_exp256(_mm256_sub_ps(zero, _mm256_mul_ps(z, z)));
    __m256 erf = _mm256_mul_ps(s, _mm256_fnmadd_ps(_mm256_mul_ps(t, poly), ex, one));
    return _mm256_mul_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.5f)), _mm256_add_ps(one, erf));
  }
  if (act == 2) return _mm256_max_ps(x, zero);
  if (act == 3) {  /* SiLU */
    __m256 e = attn_exp256(_mm256_sub_ps(zero, x));
    return _mm256_mul_ps(x, attn_rcp256(_mm256_add_ps(_mm256_set1_ps(1.0f), e)));
  }
  return x;
}

static inline float gemm_act_scalar(float x, int act) {
  if (act == 1) return gelu_exact(x);
  if (act == 2) return x > 0.0f ? x : 0.0f;
  if (act == 3) return silu_exact(x);
  return x;
}

/* Compute 6x16 output tile (clamped duplicate rows for mr<6) and apply epilogue. */
static inline void gemm_micro(const float *A, int lda, const float *Bp, int K, int mr,
                              const float *bias, const float *res, int res_stride,
                              float *C, int ldc, int ncols, int act, int has_bias, int has_res) {
  const float *ap0 = A;
  const float *ap1 = A + (long)(mr > 1 ? 1 : 0) * lda;
  const float *ap2 = A + (long)(mr > 2 ? 2 : 0) * lda;
  const float *ap3 = A + (long)(mr > 3 ? 3 : 0) * lda;
  const float *ap4 = A + (long)(mr > 4 ? 4 : 0) * lda;
  const float *ap5 = A + (long)(mr > 5 ? 5 : 0) * lda;
  __m256 c00 = _mm256_setzero_ps(), c01 = c00, c10 = c00, c11 = c00;
  __m256 c20 = c00, c21 = c00, c30 = c00, c31 = c00;
  __m256 c40 = c00, c41 = c00, c50 = c00, c51 = c00;
  const float *kp = Bp;
  for (int k = 0; k < K; k++) {
    __m256 b0 = _mm256_loadu_ps(kp);
    __m256 b1 = _mm256_loadu_ps(kp + 8);
    __m256 q;
    q = _mm256_broadcast_ss(ap0 + k); c00 = _mm256_fmadd_ps(q, b0, c00); c01 = _mm256_fmadd_ps(q, b1, c01);
    q = _mm256_broadcast_ss(ap1 + k); c10 = _mm256_fmadd_ps(q, b0, c10); c11 = _mm256_fmadd_ps(q, b1, c11);
    q = _mm256_broadcast_ss(ap2 + k); c20 = _mm256_fmadd_ps(q, b0, c20); c21 = _mm256_fmadd_ps(q, b1, c21);
    q = _mm256_broadcast_ss(ap3 + k); c30 = _mm256_fmadd_ps(q, b0, c30); c31 = _mm256_fmadd_ps(q, b1, c31);
    q = _mm256_broadcast_ss(ap4 + k); c40 = _mm256_fmadd_ps(q, b0, c40); c41 = _mm256_fmadd_ps(q, b1, c41);
    q = _mm256_broadcast_ss(ap5 + k); c50 = _mm256_fmadd_ps(q, b0, c50); c51 = _mm256_fmadd_ps(q, b1, c51);
    kp += 16;
  }
  if (ncols == 16) {
    __m256 b0 = has_bias ? _mm256_loadu_ps(bias) : _mm256_setzero_ps();
    __m256 b1 = has_bias ? _mm256_loadu_ps(bias + 8) : _mm256_setzero_ps();
#define GEMM_EPI_ROW(R, X0, X1) do { \
      if (has_bias) { X0 = _mm256_add_ps(X0, b0); X1 = _mm256_add_ps(X1, b1); } \
      if (act) { X0 = gemm_act_vec(X0, act); X1 = gemm_act_vec(X1, act); } \
      if (mr > (R)) { \
        if (has_res) { \
          const float *rr = res + (long)(R) * res_stride; \
          X0 = _mm256_add_ps(X0, _mm256_loadu_ps(rr)); \
          X1 = _mm256_add_ps(X1, _mm256_loadu_ps(rr + 8)); \
        } \
        float *cr = C + (long)(R) * ldc; \
        _mm256_storeu_ps(cr, X0); _mm256_storeu_ps(cr + 8, X1); \
      } \
    } while (0)
    GEMM_EPI_ROW(0, c00, c01);
    GEMM_EPI_ROW(1, c10, c11);
    GEMM_EPI_ROW(2, c20, c21);
    GEMM_EPI_ROW(3, c30, c31);
    GEMM_EPI_ROW(4, c40, c41);
    GEMM_EPI_ROW(5, c50, c51);
#undef GEMM_EPI_ROW
  } else {
    float tmp[6][16] __attribute__((aligned(64)));
    _mm256_store_ps(&tmp[0][0], c00); _mm256_store_ps(&tmp[0][8], c01);
    _mm256_store_ps(&tmp[1][0], c10); _mm256_store_ps(&tmp[1][8], c11);
    _mm256_store_ps(&tmp[2][0], c20); _mm256_store_ps(&tmp[2][8], c21);
    _mm256_store_ps(&tmp[3][0], c30); _mm256_store_ps(&tmp[3][8], c31);
    _mm256_store_ps(&tmp[4][0], c40); _mm256_store_ps(&tmp[4][8], c41);
    _mm256_store_ps(&tmp[5][0], c50); _mm256_store_ps(&tmp[5][8], c51);
    for (int r = 0; r < mr; r++) {
      float *cr = C + (long)r * ldc;
      const float *rr = has_res ? res + (long)r * res_stride : 0;
      for (int c = 0; c < ncols; c++) {
        float v = tmp[r][c];
        if (has_bias) v += bias[c];
        if (act) v = gemm_act_scalar(v, act);
        if (has_res) v += rr[c];
        cr[c] = v;
      }
    }
  }
}

void gemm_f32(const float *A, const float *Bp, const float *bias, const float *res, float *C,
              int M, int N, int K, int lda, int ldc, int act, int has_bias, int has_res, int res_stride) {
  const int npanels = (N + 15) / 16;
  const int ngroups = (M + 5) / 6;
  #pragma omp parallel if(ngroups > 1 && (long)M * N * K >= 65536)
  {
    int tid = omp_get_thread_num();
    int nt = omp_get_num_threads();
    int g0 = (int)((long)ngroups * tid / nt);
    int g1 = (int)((long)ngroups * (tid + 1) / nt);
    int max_g = 16384 / K;
    if (max_g < 1) max_g = 1;
    for (int gc = g0; gc < g1; gc += max_g) {
      int ge = gc + max_g < g1 ? gc + max_g : g1;
      for (int jp = 0; jp < npanels; jp++) {
        const float *Bp_panel = Bp + (long)jp * K * 16;
        int j = jp * 16;
        int ncols = N - j < 16 ? N - j : 16;
        const float *biasp = has_bias ? bias + j : 0;
        for (int g = gc; g < ge; g++) {
          int i0 = g * 6;
          int mr = M - i0 < 6 ? M - i0 : 6;
          gemm_micro(A + (long)i0 * lda, lda, Bp_panel, K, mr, biasp,
                     has_res ? res + (long)i0 * res_stride + j : 0, res_stride,
                     C + (long)i0 * ldc + j, ldc, ncols, act, has_bias, has_res);
        }
      }
    }
  }
}


/* ---------------- Segmentation head helpers ---------------- */
void bilinear_nhwc(const float *x, float *out, int B, int Hin, int Win, int Hout, int Wout, int C) {
  const float sy_scale = (float)((double)Hin / (double)Hout);
  const float sx_scale = (float)((double)Win / (double)Wout);
  #pragma omp parallel for schedule(static) if((long)B * Hout * Wout * C >= 32768)
  for (long row = 0; row < (long)B * Hout; row++) {
    int b = (int)(row / Hout);
    int oy = (int)(row % Hout);
    float sy = ((float)oy + 0.5f) * sy_scale - 0.5f;
    if (sy < 0.0f) sy = 0.0f;
    int y0 = (int)floorf(sy);
    if (y0 > Hin - 1) y0 = Hin - 1;
    int y1 = y0 + 1 < Hin ? y0 + 1 : Hin - 1;
    float wy = sy - (float)y0;
    float wy0 = 1.0f - wy;
    for (int ox = 0; ox < Wout; ox++) {
      float sx = ((float)ox + 0.5f) * sx_scale - 0.5f;
      if (sx < 0.0f) sx = 0.0f;
      int x0 = (int)floorf(sx);
      if (x0 > Win - 1) x0 = Win - 1;
      int x1 = x0 + 1 < Win ? x0 + 1 : Win - 1;
      float wx = sx - (float)x0;
      float wx0 = 1.0f - wx;
      const float *r00 = x + ((((long)b * Hin + y0) * Win + x0) * C);
      const float *r01 = x + ((((long)b * Hin + y0) * Win + x1) * C);
      const float *r10 = x + ((((long)b * Hin + y1) * Win + x0) * C);
      const float *r11 = x + ((((long)b * Hin + y1) * Win + x1) * C);
      float *o = out + ((((long)b * Hout + oy) * Wout + ox) * C);
      int c = 0;
      __m256 vwx0 = _mm256_set1_ps(wx0), vwx1 = _mm256_set1_ps(wx);
      __m256 vwy0 = _mm256_set1_ps(wy0), vwy1 = _mm256_set1_ps(wy);
      for (; c + 8 <= C; c += 8) {
        __m256 top = _mm256_fmadd_ps(vwx1, _mm256_loadu_ps(r01 + c), _mm256_mul_ps(vwx0, _mm256_loadu_ps(r00 + c)));
        __m256 bot = _mm256_fmadd_ps(vwx1, _mm256_loadu_ps(r11 + c), _mm256_mul_ps(vwx0, _mm256_loadu_ps(r10 + c)));
        _mm256_storeu_ps(o + c, _mm256_fmadd_ps(vwy1, bot, _mm256_mul_ps(vwy0, top)));
      }
      for (; c < C; c++) {
        float top = wx0 * r00[c] + wx * r01[c];
        float bot = wx0 * r10[c] + wx * r11[c];
        o[c] = wy0 * top + wy * bot;
      }
    }
  }
}

void dwconv3x3_nhwc(const float *x, const float *w, const float *bias, float *y,
                    int B, int H, int W, int C) {
  #pragma omp parallel for schedule(static) if((long)B * H * W * C >= 32768)
  for (long row = 0; row < (long)B * H; row++) {
    int b = (int)(row / H);
    int oy = (int)(row % H);
    for (int ox = 0; ox < W; ox++) {
      float *o = y + ((((long)b * H + oy) * W + ox) * C);
      int c = 0;
      for (; c + 8 <= C; c += 8) {
        __m256 acc = _mm256_loadu_ps(bias + c);
        for (int kh = 0; kh < 3; kh++) {
          int iy = oy + kh - 1;
          if (iy < 0 || iy >= H) continue;
          for (int kw = 0; kw < 3; kw++) {
            int ix = ox + kw - 1;
            if (ix < 0 || ix >= W) continue;
            const float *xp = x + ((((long)b * H + iy) * W + ix) * C) + c;
            const float *wp = w + (long)(kh * 3 + kw) * C + c;
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xp), _mm256_loadu_ps(wp), acc);
          }
        }
        _mm256_storeu_ps(o + c, acc);
      }
      for (; c < C; c++) {
        float acc = bias[c];
        for (int kh = 0; kh < 3; kh++) {
          int iy = oy + kh - 1;
          if (iy < 0 || iy >= H) continue;
          for (int kw = 0; kw < 3; kw++) {
            int ix = ox + kw - 1;
            if (ix < 0 || ix >= W) continue;
            acc += x[(((long)b * H + iy) * W + ix) * C + c] * w[(long)(kh * 3 + kw) * C + c];
          }
        }
        o[c] = acc;
      }
    }
  }
}

/* C[M,N] = A[M,K] @ Bt[N,K]^T + bias_scalar, packing 16-column panels on the fly. */
void gemm_bt_f32(const float *A, const float *Bt, float *C, int M, int N, int K,
                 int lda, int ldb, int ldc, float bias_scalar) {
  const int npanels = (N + 15) / 16;
  #pragma omp parallel if((long)M * N * K >= 65536)
  {
    float *panel = (float *)malloc((size_t)K * 16 * sizeof(float));
    float bias16[16];
    for (int i = 0; i < 16; i++) bias16[i] = bias_scalar;
    if (panel != 0) {
      #pragma omp for schedule(static)
      for (int jp = 0; jp < npanels; jp++) {
        int j0 = jp * 16;
        int ncols = N - j0 < 16 ? N - j0 : 16;
        for (int k = 0; k < K; k++) {
          for (int c = 0; c < ncols; c++) panel[(long)k * 16 + c] = Bt[(long)(j0 + c) * ldb + k];
          for (int c = ncols; c < 16; c++) panel[(long)k * 16 + c] = 0.0f;
        }
        for (int i0 = 0; i0 < M; i0 += 6) {
          int mr = M - i0 < 6 ? M - i0 : 6;
          gemm_micro(A + (long)i0 * lda, lda, panel, K, mr, bias16, 0, 0,
                     C + (long)i0 * ldc + j0, ldc, ncols, 0, 1, 0);
        }
      }
    }
    free(panel);
  }
}

void omp_set_threads(int n) {
#ifdef _OPENMP
  omp_set_num_threads(n);
#else
  (void)n;
#endif
}
"""

_SIGNATURES = {
    "gelu_inplace": ([ctypes.c_void_p, ctypes.c_long], None),
    "silu_inplace": ([ctypes.c_void_p, ctypes.c_long], None),
    "relu_inplace": ([ctypes.c_void_p, ctypes.c_long], None),
    "res_add": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long], None),
    "bias_add": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "bias_add_res": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "gelu_bias": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "gelu_bias_res": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "relu_bias": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "relu_bias_res": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "silu_bias": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "silu_bias_res": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_int], None),
    "softmax_inplace": ([ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_float], None),
    "layernorm_f32": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_long, ctypes.c_int, ctypes.c_float], None),
    "split_qkv": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int], None),
    "split_qkv_mha": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_long, ctypes.c_long, ctypes.c_int, ctypes.c_int], None),
    "merge_heads": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long, ctypes.c_long,
                     ctypes.c_int, ctypes.c_int], None),
    "deform_sample_f32": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                           ctypes.c_int, ctypes.c_int, ctypes.c_int], None),
    "im2col_3x3_nhwc": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], None),
    "fused_attention_qkv": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float], None),
    "gemm_f32": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], None),
    "bilinear_nhwc": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, ctypes.c_int], None),
    "dwconv3x3_nhwc": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int], None),
    "gemm_bt_f32": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float], None),
    "omp_set_threads": ([ctypes.c_int], None),
}

_KERNELS = None
_TRIED = False


def _cache_dir() -> str:
  return os.environ.get("RFDETR_CPU_KERNEL_CACHE") or os.path.join(
      os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "rfdetr_cpu_kernels")


def _compiler() -> str | None:
  for cand in (os.environ.get("CC"), "cc", "gcc", "clang"):
    if cand and shutil.which(cand):
      return shutil.which(cand)
  return None


def _physical_cores() -> int:
  try:
    pairs = set()
    phys = cid = None
    with open("/proc/cpuinfo") as f:
      for line in f:
        if line.startswith("processor"):
          phys = cid = None
        elif line.startswith("physical id"):
          phys = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
          cid = line.split(":", 1)[1].strip()
          if phys is not None and cid is not None:
            pairs.add((phys, cid))
            phys = cid = None
    if pairs:
      return len(pairs)
  except Exception:
    pass
  return os.cpu_count() or 1


def _has_avx2_fma() -> bool:
  try:
    with open("/proc/cpuinfo") as f:
      for line in f:
        if line.startswith("flags"):
          flags = set(line.split(":", 1)[1].split())
          return "avx2" in flags and "fma" in flags
  except Exception:
    pass
  return True


def load_kernels():
  """Compile (once, cached) and load the C/OpenMP helper library, or None."""
  global _KERNELS, _TRIED
  if _TRIED:
    return _KERNELS
  _TRIED = True
  if os.environ.get("RFDETR_CPU_KERNELS", "1") == "0":
    return None
  if not _has_avx2_fma():
    return None
  # keep OpenMP workers on physical cores and avoid migration between SMT siblings
  os.environ.setdefault("OMP_PROC_BIND", "spread")
  os.environ.setdefault("OMP_PLACES", "cores")
  cc = _compiler()
  if cc is None:
    return None
  flags = ["-O3", "-march=native", "-mavx2", "-mfma", "-ffast-math", "-fopenmp", "-shared", "-fPIC"]
  key = hashlib.sha256((_C_SOURCE + " ".join(flags) + platform.machine() + platform.platform()).encode()).hexdigest()[:16]
  cdir = _cache_dir()
  so_path = os.path.join(cdir, f"rfdetr_cpu_kernels_{key}.so")
  if not os.path.exists(so_path):
    try:
      os.makedirs(cdir, exist_ok=True)
      fd, c_path = tempfile.mkstemp(suffix=".c", dir=cdir)
      with os.fdopen(fd, "w") as f:
        f.write(_C_SOURCE)
      tmp_so = so_path + f".{os.getpid()}.tmp"
      cmd = [cc, *flags, "-o", tmp_so, c_path, "-lm"]
      res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
      os.unlink(c_path)
      if res.returncode != 0:
        return None
      os.replace(tmp_so, so_path)
    except Exception:
      return None
  try:
    lib = ctypes.CDLL(so_path)
    for name, (argtypes, restype) in _SIGNATURES.items():
      fn = getattr(lib, name, None)
      if fn is None:
        return None
      fn.argtypes = argtypes
      fn.restype = restype
    nt = os.environ.get("RFDETR_OMP_THREADS") or os.environ.get("OMP_NUM_THREADS") or os.environ.get("RFDETR_CPU_THREADS")
    if nt is None:
      nt = _physical_cores()
    lib.omp_set_threads(int(nt))
    _KERNELS = lib
  except Exception:
    _KERNELS = None
  return _KERNELS
