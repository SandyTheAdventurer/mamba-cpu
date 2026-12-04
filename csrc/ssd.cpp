#include "ssd.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "common.h"
#include "parallel.h"

namespace mamba_cpu {

namespace {

// Per-(batch, head) view of the inputs. Strides are in elements.
struct HeadView {
  const float* x;    // x[t * x_st + p]
  const float* dt;   // dt[t * dt_st]
  const float* B;    // B[t * bc_st + n]
  const float* C;
  const int64_t* seq;  // seq[t], or null
  float A;
  int64_t x_st, dt_st, bc_st;
};

MAMBA_INLINE HeadView head_view(const ChunkScanParams& p, int64_t b, int64_t h) {
  const int64_t H = p.nheads, P = p.headdim, N = p.dstate, G = p.ngroups, L = p.seqlen;
  const int64_t g = h / (H / G);
  return {
      p.x + (b * L * H + h) * P,
      p.dt + b * L * H + h,
      p.B + (b * L * G + g) * N,
      p.C + (b * L * G + g) * N,
      p.seq_idx ? p.seq_idx + b * L : nullptr,
      p.A[h],
      H * P,
      H,
      G * N,
  };
}

// Decay for step t: zero where a new packed sequence starts.
MAMBA_INLINE float decay(const HeadView& v, int64_t t, float dt) {
  if (v.seq && t > 0 && v.seq[t] != v.seq[t - 1]) return 0.f;
  return std::exp(dt * v.A);
}

// One step for headdim rows [0, rows): s_out = a * s_in + dt * x B^T, and
// y = s_out C if y is non-null. s_in may equal s_out. Rows go four at a time so
// each B / C load feeds four rows.
MAMBA_INLINE void step(const float* s_in, float* s_out, float a, float dt, const float* xt,
                       const float* __restrict Bt, const float* __restrict Ct, float* yt,
                       int64_t rows, int64_t N) {
  int64_t p = 0;
  for (; p + 4 <= rows; p += 4) {
    const float c0 = dt * xt[p], c1 = dt * xt[p + 1], c2 = dt * xt[p + 2], c3 = dt * xt[p + 3];
    const float* i0 = s_in + p * N;
    const float* i1 = i0 + N;
    const float* i2 = i1 + N;
    const float* i3 = i2 + N;
    float* o0 = s_out + p * N;
    float* o1 = o0 + N;
    float* o2 = o1 + N;
    float* o3 = o2 + N;
    float y0 = 0.f, y1 = 0.f, y2 = 0.f, y3 = 0.f;
    MAMBA_SIMD_REDUCE(y0, y1, y2, y3)
    for (int64_t n = 0; n < N; ++n) {
      const float b = Bt[n], c = Ct[n];
      const float v0 = a * i0[n] + c0 * b;
      const float v1 = a * i1[n] + c1 * b;
      const float v2 = a * i2[n] + c2 * b;
      const float v3 = a * i3[n] + c3 * b;
      o0[n] = v0;
      o1[n] = v1;
      o2[n] = v2;
      o3[n] = v3;
      y0 += v0 * c;
      y1 += v1 * c;
      y2 += v2 * c;
      y3 += v3 * c;
    }
    if (yt) {
      yt[p] = y0;
      yt[p + 1] = y1;
      yt[p + 2] = y2;
      yt[p + 3] = y3;
    }
  }
  for (; p < rows; ++p) {
    const float coef = dt * xt[p];
    const float* si = s_in + p * N;
    float* so = s_out + p * N;
    float y = 0.f;
    MAMBA_SIMD_REDUCE(y)
    for (int64_t n = 0; n < N; ++n) {
      const float v = a * si[n] + coef * Bt[n];
      so[n] = v;
      y += v * Ct[n];
    }
    if (yt) yt[p] = y;
  }
}

// Backward through one step for headdim rows [q0, q0 + R), R = 1 or 4.
// g holds dLoss/dh_t on entry plus dy C^T is added; on exit it holds
// a * that, i.e. dLoss/dh_{t-1}. Accumulates dB_t, dC_t; returns per-row
// <g, B> in gB and <g, h_{t-1}> in gh.
template <int R>
MAMBA_INLINE void step_bwd(float* __restrict g, const float* __restrict h_t,
                           const float* __restrict h_prev, const float* dy, const float* coef,
                           float a, const float* __restrict Bt, const float* __restrict Ct,
                           float* __restrict dBt, float* __restrict dCt, float* gB, float* gh,
                           int64_t N) {
  if constexpr (R == 4) {
    float* g0 = g;
    float* g1 = g + N;
    float* g2 = g1 + N;
    float* g3 = g2 + N;
    const float *h0 = h_t, *h1 = h_t + N, *h2 = h_t + 2 * N, *h3 = h_t + 3 * N;
    const float *p0 = h_prev, *p1 = h_prev + N, *p2 = h_prev + 2 * N, *p3 = h_prev + 3 * N;
    const float d0 = dy[0], d1 = dy[1], d2 = dy[2], d3 = dy[3];
    const float e0 = coef[0], e1 = coef[1], e2 = coef[2], e3 = coef[3];
    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    MAMBA_SIMD_REDUCE(b0, b1, b2, b3, s0, s1, s2, s3)
    for (int64_t n = 0; n < N; ++n) {
      const float B = Bt[n], C = Ct[n];
      const float x0 = g0[n] + d0 * C;
      const float x1 = g1[n] + d1 * C;
      const float x2 = g2[n] + d2 * C;
      const float x3 = g3[n] + d3 * C;
      dCt[n] += d0 * h0[n] + d1 * h1[n] + d2 * h2[n] + d3 * h3[n];
      dBt[n] += x0 * e0 + x1 * e1 + x2 * e2 + x3 * e3;
      b0 += x0 * B;
      b1 += x1 * B;
      b2 += x2 * B;
      b3 += x3 * B;
      s0 += x0 * p0[n];
      s1 += x1 * p1[n];
      s2 += x2 * p2[n];
      s3 += x3 * p3[n];
      g0[n] = x0 * a;
      g1[n] = x1 * a;
      g2[n] = x2 * a;
      g3[n] = x3 * a;
    }
    gB[0] = b0, gB[1] = b1, gB[2] = b2, gB[3] = b3;
    gh[0] = s0, gh[1] = s1, gh[2] = s2, gh[3] = s3;
  } else {
    const float d = dy[0], e = coef[0];
    float b = 0.f, s = 0.f;
    MAMBA_SIMD_REDUCE(b, s)
    for (int64_t n = 0; n < N; ++n) {
      const float x = g[n] + d * Ct[n];
      dCt[n] += d * h_t[n];
      dBt[n] += x * e;
      b += x * Bt[n];
      s += x * h_prev[n];
      g[n] = x * a;
    }
    gB[0] = b;
    gh[0] = s;
  }
}

// ---- forward ---------------------------------------------------------------

// Runs headdim rows [p0, p0 + rows) of head (b, h). s: scratch of rows * dstate.
MAMBA_INLINE void fwd_block_body(const ChunkScanParams& p, int64_t b, int64_t h, int64_t p0,
                                 int64_t rows, float* s) {
  const int64_t N = p.dstate, P = p.headdim, H = p.nheads, L = p.seqlen;
  const HeadView v = head_view(p, b, h);
  const int64_t state_off = ((b * H + h) * P + p0) * N;
  if (p.initial_states) {
    std::memcpy(s, p.initial_states + state_off, rows * N * sizeof(float));
  } else {
    std::fill(s, s + rows * N, 0.f);
  }
  float* out = p.out + (b * L * H + h) * P + p0;
  for (int64_t t = 0; t < L; ++t) {
    const float dt = v.dt[t * v.dt_st];
    const float a = decay(v, t, dt);
    step(s, s, a, dt, v.x + t * v.x_st + p0, v.B + t * v.bc_st, v.C + t * v.bc_st,
         out + t * v.x_st, rows, N);
  }
  if (p.final_states) std::memcpy(p.final_states + state_off, s, rows * N * sizeof(float));
}

void fwd_block_default(const ChunkScanParams& p, int64_t b, int64_t h, int64_t p0, int64_t rows,
                       float* s) {
  fwd_block_body(p, b, h, p0, rows, s);
}

#if MAMBA_X86_DISPATCH
MAMBA_TARGET_AVX2 void fwd_block_avx2(const ChunkScanParams& p, int64_t b, int64_t h, int64_t p0,
                                      int64_t rows, float* s) {
  fwd_block_body(p, b, h, p0, rows, s);
}
#endif

// ---- backward --------------------------------------------------------------

struct BwdScratch {
  float* ckpt;    // (nchunks, headdim, dstate): state before each chunk's first step
  float* buf;     // (chunk, headdim, dstate): the states of the chunk being reversed
  float* g;       // (headdim, dstate): dLoss/dh_t
  float* dB_acc;  // (seqlen, dstate): this thread's partial dB for its current slice
  float* dC_acc;
  int64_t chunk;
};

// The backward needs every state h_{t-1}. Storing all of them would take
// seqlen * headdim * dstate floats per head, so the forward is rerun keeping
// one state per chunk, and each chunk is recomputed again while it is reversed.
MAMBA_INLINE void bwd_head_body(const ChunkScanBwdParams& bp, int64_t b, int64_t h,
                                const BwdScratch& s) {
  const ChunkScanParams& p = bp.fwd;
  const int64_t N = p.dstate, P = p.headdim, H = p.nheads, L = p.seqlen;
  const int64_t PN = P * N;
  const int64_t K = s.chunk;
  const int64_t nchunks = (L + K - 1) / K;
  const HeadView v = head_view(p, b, h);
  const int64_t state_off = (b * H + h) * PN;
  const int64_t row_off = (b * L * H + h) * P;  // + t * x_st, for x / dout / dx

  // Pass 1: chunk checkpoints.
  float* cur = s.ckpt;
  if (p.initial_states) {
    std::memcpy(cur, p.initial_states + state_off, PN * sizeof(float));
  } else {
    std::fill(cur, cur + PN, 0.f);
  }
  for (int64_t c = 0; c + 1 < nchunks; ++c) {
    float* next = s.ckpt + (c + 1) * PN;
    for (int64_t t = c * K; t < (c + 1) * K; ++t) {
      const float dt = v.dt[t * v.dt_st];
      step(t == c * K ? cur : next, next, decay(v, t, dt), dt, v.x + t * v.x_st,
           v.B + t * v.bc_st, v.C + t * v.bc_st, nullptr, P, N);
    }
    cur = next;
  }

  // Pass 2: reverse scan. g carries dLoss/dh_t back through h_t = a h_{t-1} + dt x B^T.
  float* __restrict g = s.g;
  if (bp.dfinal_states) {
    std::memcpy(g, bp.dfinal_states + state_off, PN * sizeof(float));
  } else {
    std::fill(g, g + PN, 0.f);
  }
  float dA_acc = 0.f;

  for (int64_t c = nchunks - 1; c >= 0; --c) {
    const int64_t t0 = c * K;
    const int64_t t1 = std::min(L, t0 + K);
    const float* ck = s.ckpt + c * PN;
    for (int64_t t = t0; t < t1; ++t) {
      const float dt = v.dt[t * v.dt_st];
      step(t == t0 ? ck : s.buf + (t - t0 - 1) * PN, s.buf + (t - t0) * PN, decay(v, t, dt), dt,
           v.x + t * v.x_st, v.B + t * v.bc_st, v.C + t * v.bc_st, nullptr, P, N);
    }

    for (int64_t t = t1 - 1; t >= t0; --t) {
      const float dt = v.dt[t * v.dt_st];
      const float a = decay(v, t, dt);
      const float* xt = v.x + t * v.x_st;
      const float* dyt = bp.dout + row_off + t * v.x_st;
      float* dxt = bp.dx + row_off + t * v.x_st;
      const float* __restrict Bt = v.B + t * v.bc_st;
      const float* __restrict Ct = v.C + t * v.bc_st;
      float* __restrict dBt = s.dB_acc + t * N;
      float* __restrict dCt = s.dC_acc + t * N;
      const float* h_t = s.buf + (t - t0) * PN;
      const float* h_prev = t > t0 ? s.buf + (t - t0 - 1) * PN : ck;

      float ddt = 0.f;
      float da = 0.f;  // dLoss/da
      float coef[4], gB[4], gh[4];
      int64_t q = 0;
      auto finish = [&](int64_t q0, int r) {
        for (int i = 0; i < r; ++i) {
          dxt[q0 + i] = dt * gB[i];
          ddt += xt[q0 + i] * gB[i];
          da += gh[i];
        }
      };
      for (; q + 4 <= P; q += 4) {
        for (int i = 0; i < 4; ++i) coef[i] = dt * xt[q + i];
        step_bwd<4>(g + q * N, h_t + q * N, h_prev + q * N, dyt + q, coef, a, Bt, Ct, dBt, dCt,
                    gB, gh, N);
        finish(q, 4);
      }
      for (; q < P; ++q) {
        coef[0] = dt * xt[q];
        step_bwd<1>(g + q * N, h_t + q * N, h_prev + q * N, dyt + q, coef, a, Bt, Ct, dBt, dCt,
                    gB, gh, N);
        finish(q, 1);
      }
      // a = exp(dt * A); zero (and constant) at a sequence reset.
      ddt += da * a * v.A;
      dA_acc += da * a * dt;
      bp.ddt[(b * L + t) * H + h] = ddt;
    }
  }

  if (bp.dinitial_states) std::memcpy(bp.dinitial_states + state_off, g, PN * sizeof(float));
  bp.dA_part[b * H + h] = dA_acc;
}

void bwd_head_default(const ChunkScanBwdParams& p, int64_t b, int64_t h, const BwdScratch& s) {
  bwd_head_body(p, b, h, s);
}

#if MAMBA_X86_DISPATCH
MAMBA_TARGET_AVX2 void bwd_head_avx2(const ChunkScanBwdParams& p, int64_t b, int64_t h,
                                     const BwdScratch& s) {
  bwd_head_body(p, b, h, s);
}
#endif

}  // namespace

void chunk_scan_fwd_f32(const ChunkScanParams& p, int num_threads) {
  const int64_t N = p.dstate, P = p.headdim, L = p.seqlen;
  const int64_t heads = p.batch * p.nheads;
  num_threads = clamp_threads(num_threads, heads * P * N * L, 1 << 15);

  // Every headdim row is an independent recurrence, so heads are split into
  // row blocks when there are too few heads to keep the threads busy.
  int64_t rows = P;
  while (rows % 2 == 0 && rows > 4 && heads * (P / rows) < 4 * num_threads) rows /= 2;
  const int64_t blocks = P / rows;

#if MAMBA_X86_DISPATCH
  const auto block_fn = use_avx2() ? fwd_block_avx2 : fwd_block_default;
#else
  const auto block_fn = fwd_block_default;
#endif
  parallel_for(0, heads * blocks, num_threads, [&](int64_t lo, int64_t hi) {
    std::vector<float> s(rows * N);
    for (int64_t i = lo; i < hi; ++i) {
      const int64_t bh = i / blocks;
      block_fn(p, bh / p.nheads, bh % p.nheads, (i % blocks) * rows, rows, s.data());
    }
  });
}

void chunk_scan_bwd_f32(const ChunkScanBwdParams& bp, int num_threads) {
  const ChunkScanParams& p = bp.fwd;
  const int64_t N = p.dstate, P = p.headdim, H = p.nheads, L = p.seqlen;
  const int64_t heads_per_group = H / p.ngroups;
  num_threads = clamp_threads(num_threads, p.batch * H * P * N * L, 1 << 14);

  // Checkpoint spacing K: the chunk being reversed (K states) should stay in
  // L2 (~512 KiB), unless that many checkpoints (seqlen / K states) would pass
  // 32 MiB per thread, in which case K grows to bound memory instead.
  const int64_t state_bytes = P * N * static_cast<int64_t>(sizeof(float));
  const int64_t K_cache = std::max<int64_t>(4, (int64_t{512} << 10) / state_bytes);
  const int64_t K_mem = (L * state_bytes + (int64_t{32} << 20) - 1) / (int64_t{32} << 20);
  const int64_t K = std::max<int64_t>(1, std::min<int64_t>(L, std::max(K_cache, K_mem)));
  const int64_t nchunks = std::max<int64_t>(1, (L + K - 1) / K);

#if MAMBA_X86_DISPATCH
  const auto head_fn = use_avx2() ? bwd_head_avx2 : bwd_head_default;
#else
  const auto head_fn = bwd_head_default;
#endif

  // dB/dC are shared by every head of a (batch, group) slice. Threads own
  // contiguous head ranges, so each accumulates its current slice locally and
  // flushes it once under that slice's lock.
  std::vector<std::mutex> slice_locks(p.batch * p.ngroups);

  parallel_for(0, p.batch * H, num_threads, [&](int64_t lo, int64_t hi) {
    std::vector<float> ckpt(nchunks * P * N), buf(K * P * N), g(P * N);
    std::vector<float> dB_acc(L * N), dC_acc(L * N);
    const BwdScratch scratch{ckpt.data(), buf.data(), g.data(), dB_acc.data(), dC_acc.data(), K};
    int64_t cur_slice = -1;

    auto flush = [&] {
      if (cur_slice < 0) return;
      std::lock_guard<std::mutex> lock(slice_locks[cur_slice]);
      const int64_t b = cur_slice / p.ngroups, grp = cur_slice % p.ngroups;
      for (int64_t t = 0; t < L; ++t) {
        float* dB = bp.dB + ((b * L + t) * p.ngroups + grp) * N;
        float* dC = bp.dC + ((b * L + t) * p.ngroups + grp) * N;
        const float* sB = dB_acc.data() + t * N;
        const float* sC = dC_acc.data() + t * N;
        for (int64_t n = 0; n < N; ++n) {
          dB[n] += sB[n];
          dC[n] += sC[n];
        }
      }
    };

    for (int64_t bh = lo; bh < hi; ++bh) {
      const int64_t b = bh / H, h = bh % H;
      const int64_t slice = b * p.ngroups + h / heads_per_group;
      if (slice != cur_slice) {
        flush();
        cur_slice = slice;
        std::fill(dB_acc.begin(), dB_acc.end(), 0.f);
        std::fill(dC_acc.begin(), dC_acc.end(), 0.f);
      }
      head_fn(bp, b, h, scratch);
    }
    flush();
  });
}

}  // namespace mamba_cpu
