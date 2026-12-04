#include "decode.h"

#include <vector>

#include "common.h"
#include "parallel.h"

namespace mamba_cpu {

namespace {

using namespace detail;

// ---- selective_state_update -------------------------------------------------

// One (batch, head, headdim) row. a_buf: scratch of size dstate.
MAMBA_INLINE void state_update_row_body(const StateUpdateParams& p, int64_t idx,
                                        float* __restrict a_buf) {
  const int64_t N = p.dstate;
  const int64_t P = p.headdim;
  const int64_t b = idx / (p.nheads * P);
  const int64_t h = (idx / P) % p.nheads;
  const int64_t i = idx % P;
  const int64_t g = h / (p.nheads / p.ngroups);

  float dt = p.dt[b * p.dt_s[0] + h * p.dt_s[1] + i * p.dt_s[2]];
  if (p.dt_bias) dt += p.dt_bias[h * p.dt_bias_s[0] + i * p.dt_bias_s[1]];
  if (p.dt_softplus) dt = softplus(dt);
  const float x = p.x[b * p.x_s[0] + h * p.x_s[1] + i * p.x_s[2]];
  const float dt_x = dt * x;

  const float* A = p.A + h * p.A_s[0] + i * p.A_s[1];
  const float* __restrict B = p.B + b * p.B_s[0] + g * p.B_s[1];
  const float* __restrict C = p.C + b * p.C_s[0] + g * p.C_s[1];
  float* __restrict s = p.state + idx * N;

  float y = 0.f;
  if (p.A_s[2] == 0) {
    // Mamba-2: one A per head, broadcast over dstate, so one decay per row.
    const float a = exp_approx(dt * A[0]);
    MAMBA_SIMD_REDUCE(y)
    for (int64_t n = 0; n < N; ++n) {
      const float hn = a * s[n] + dt_x * B[n];
      s[n] = hn;
      y += hn * C[n];
    }
  } else {
    const float* __restrict Ac = A;
    if (p.A_s[2] != 1) {
      for (int64_t n = 0; n < N; ++n) a_buf[n] = A[n * p.A_s[2]];
      Ac = a_buf;
    }
    MAMBA_SIMD_REDUCE(y)
    for (int64_t n = 0; n < N; ++n) {
      const float hn = exp_approx(dt * Ac[n]) * s[n] + dt_x * B[n];
      s[n] = hn;
      y += hn * C[n];
    }
  }
  if (p.D) y += x * p.D[h * p.D_s[0] + i * p.D_s[1]];
  if (p.z) {
    const float z = p.z[b * p.z_s[0] + h * p.z_s[1] + i * p.z_s[2]];
    y *= z * sigmoid(z);
  }
  p.out[idx] = y;
}

void state_update_rows_default(const StateUpdateParams& p, int64_t lo, int64_t hi, float* buf) {
  for (int64_t idx = lo; idx < hi; ++idx) state_update_row_body(p, idx, buf);
}

#if MAMBA_X86_DISPATCH
MAMBA_TARGET_AVX2 void state_update_rows_avx2(const StateUpdateParams& p, int64_t lo, int64_t hi,
                                              float* buf) {
  for (int64_t idx = lo; idx < hi; ++idx) state_update_row_body(p, idx, buf);
}
#endif

// ---- causal_conv1d_update ---------------------------------------------------

// Writes the pre-activation output; silu is applied afterwards in one pass.

// Single new token with a compile-time width: no window buffer, fully unrolled.
template <int W>
void conv_update_rows_step(const ConvUpdateParams& p, int64_t lo, int64_t hi) {
  const int64_t S = p.state_len;
  for (int64_t idx = lo; idx < hi; ++idx) {
    const int64_t b = idx / p.dim;
    const int64_t d = idx % p.dim;
    float* state = p.conv_state + idx * S;
    const float x = p.x[b * p.x_s[0] + d * p.x_s[1]];
    const float* w = p.weight + d * p.weight_s[0];
    const int64_t ws = p.weight_s[1];
    const float* tail = state + S - (W - 1);  // the W-1 most recent past values
    float acc = p.bias ? p.bias[d * p.bias_s] : 0.f;
    for (int k = 0; k < W - 1; ++k) acc += w[k * ws] * tail[k];
    acc += w[(W - 1) * ws] * x;
    p.out[idx] = acc;
    for (int64_t j = 0; j + 1 < S; ++j) state[j] = state[j + 1];
    state[S - 1] = x;
  }
}

// Any width and number of tokens. win: scratch of size state_len + seqlen.
void conv_update_rows_generic(const ConvUpdateParams& p, int64_t lo, int64_t hi, float* win) {
  const int64_t S = p.state_len;
  const int64_t L = p.seqlen;
  const int64_t W = p.width;
  for (int64_t idx = lo; idx < hi; ++idx) {
    const int64_t b = idx / p.dim;
    const int64_t d = idx % p.dim;
    float* state = p.conv_state + idx * S;
    const float* x = p.x + b * p.x_s[0] + d * p.x_s[1];
    const float* w = p.weight + d * p.weight_s[0];
    const float bias = p.bias ? p.bias[d * p.bias_s] : 0.f;

    for (int64_t j = 0; j < S; ++j) win[j] = state[j];
    for (int64_t t = 0; t < L; ++t) win[S + t] = x[t * p.x_s[2]];
    float* out = p.out + idx * L;
    for (int64_t t = 0; t < L; ++t) {
      // Token t sits at win[S + t]; its window ends there.
      const float* wnd = win + S + t - (W - 1);
      float acc = bias;
      for (int64_t k = 0; k < W; ++k) acc += w[k * p.weight_s[1]] * wnd[k];
      out[t] = acc;
    }
    for (int64_t j = 0; j < S; ++j) state[j] = win[L + j];
  }
}

MAMBA_INLINE void silu_inplace_body(float* __restrict v, int64_t n) {
  MAMBA_SIMD
  for (int64_t i = 0; i < n; ++i) v[i] = v[i] / (1.f + exp_approx(-v[i]));
}

void silu_inplace_default(float* v, int64_t n) { silu_inplace_body(v, n); }

#if MAMBA_X86_DISPATCH
MAMBA_TARGET_AVX2 void silu_inplace_avx2(float* v, int64_t n) { silu_inplace_body(v, n); }
#endif

void silu_inplace(float* v, int64_t n) {
#if MAMBA_X86_DISPATCH
  if (use_avx2()) return silu_inplace_avx2(v, n);
#endif
  silu_inplace_default(v, n);
}

void conv_update_rows(const ConvUpdateParams& p, int64_t lo, int64_t hi) {
  if (p.seqlen == 1 && p.width >= 2 && p.width <= 4) {
    switch (p.width) {
      case 2: conv_update_rows_step<2>(p, lo, hi); break;
      case 3: conv_update_rows_step<3>(p, lo, hi); break;
      default: conv_update_rows_step<4>(p, lo, hi); break;
    }
  } else {
    std::vector<float> win(p.state_len + p.seqlen);
    conv_update_rows_generic(p, lo, hi, win.data());
  }
  if (p.silu) silu_inplace(p.out + lo * p.seqlen, (hi - lo) * p.seqlen);
}

}  // namespace

void selective_state_update_f32(const StateUpdateParams& p, int num_threads) {
  const int64_t rows = p.batch * p.nheads * p.headdim;
  // A decode step is tiny; threads only pay off for large batches.
  num_threads = clamp_threads(num_threads, rows * p.dstate, 1 << 16);
#if MAMBA_X86_DISPATCH
  const auto rows_fn = use_avx2() ? state_update_rows_avx2 : state_update_rows_default;
#else
  const auto rows_fn = state_update_rows_default;
#endif
  parallel_for(0, rows, num_threads, [&](int64_t lo, int64_t hi) {
    std::vector<float> buf(p.dstate);
    rows_fn(p, lo, hi, buf.data());
  });
}

void causal_conv1d_update_f32(const ConvUpdateParams& p, int num_threads) {
  const int64_t rows = p.batch * p.dim;
  num_threads = clamp_threads(num_threads, rows * (p.state_len + p.seqlen * p.width), 1 << 16);
  parallel_for(0, rows, num_threads,
               [&](int64_t lo, int64_t hi) { conv_update_rows(p, lo, hi); });
}

}  // namespace mamba_cpu
