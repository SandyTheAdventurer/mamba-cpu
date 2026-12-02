#pragma once

#include <cstdint>

namespace mamba_cpu {

// One decode step of the selective scan, updating state in place.
// Shapes use the multi-head layout; Mamba-1 is nheads = 1.
//   state      : (batch, nheads, headdim, dstate)  contiguous
//   x, dt, z   : (batch, nheads, headdim)          strided
//   A          : (nheads, headdim, dstate)         strided (stride 0 broadcasts are fine)
//   B, C       : (batch, ngroups, dstate)          strided, dstate stride must be 1
//   D, dt_bias : (nheads, headdim)                 strided
//   out        : (batch, nheads, headdim)          contiguous
// D, z and dt_bias may be null. Strides are in elements.
struct StateUpdateParams {
  float* state;
  const float* x;
  const float* dt;
  const float* A;
  const float* B;
  const float* C;
  const float* D;
  const float* z;
  const float* dt_bias;
  float* out;
  int64_t batch, nheads, headdim, dstate, ngroups;
  int64_t x_s[3], dt_s[3], z_s[3], A_s[3], B_s[2], C_s[2], D_s[2], dt_bias_s[2];
  bool dt_softplus;
};

void selective_state_update_f32(const StateUpdateParams& p, int num_threads);

// Causal depthwise conv over new tokens, updating conv_state in place.
//   x          : (batch, dim, seqlen)  strided
//   conv_state : (batch, dim, state_len) contiguous, state_len >= width - 1
//   weight     : (dim, width)          strided
//   bias       : (dim)                 strided, may be null
//   out        : (batch, dim, seqlen)  contiguous
// The window for each token is the last `width` values of cat(conv_state, x);
// afterwards conv_state holds the last state_len values of cat(conv_state, x).
struct ConvUpdateParams {
  const float* x;
  float* conv_state;
  const float* weight;
  const float* bias;
  float* out;
  int64_t batch, dim, seqlen, state_len, width;
  int64_t x_s[3], weight_s[2], bias_s;
  bool silu;
};

void causal_conv1d_update_f32(const ConvUpdateParams& p, int num_threads);

}  // namespace mamba_cpu
