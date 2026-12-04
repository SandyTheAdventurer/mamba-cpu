#pragma once

#include <cstdint>

namespace mamba_cpu {

// Mamba-2 (SSD) scan. Each head has one scalar decay per step, shared by its
// (headdim, dstate) state:
//
//   h_t = exp(dt_t * A) * h_{t-1} + dt_t * x_t B_t^T      (headdim x dstate)
//   y_t = h_t C_t
//
// dt arrives already biased, softplus'd and clamped, and D / z are applied by
// the caller, so the kernel only runs the recurrence. Where seq_idx changes
// between t-1 and t the state is reset to zero instead of decayed (packed
// sequences); initial_states seed the first step of each batch row.
//
// All tensors are contiguous float32 except seq_idx (int64). Shapes:
//   x, out                     : (batch, seqlen, nheads, headdim)
//   dt                         : (batch, seqlen, nheads)
//   A                          : (nheads)
//   B, C                       : (batch, seqlen, ngroups, dstate)
//   initial_states, final_states : (batch, nheads, headdim, dstate)
//   seq_idx                    : (batch, seqlen)
// initial_states, final_states and seq_idx may be null.
struct ChunkScanParams {
  const float* x;
  const float* dt;
  const float* A;
  const float* B;
  const float* C;
  const float* initial_states;
  const int64_t* seq_idx;
  float* out;
  float* final_states;
  int64_t batch;
  int64_t seqlen;
  int64_t nheads;
  int64_t headdim;
  int64_t dstate;
  int64_t ngroups;
};

void chunk_scan_fwd_f32(const ChunkScanParams& p, int num_threads);

// Backward pass. Reads the forward inputs plus:
//   dout             : (batch, seqlen, nheads, headdim)
//   dfinal_states    : (batch, nheads, headdim, dstate), may be null
// Writes:
//   dx               : (batch, seqlen, nheads, headdim)
//   ddt              : (batch, seqlen, nheads)
//   dA_part          : (batch, nheads)  -- per-batch partials, caller sums over batch
//   dB, dC           : (batch, seqlen, ngroups, dstate), must be zero-initialized
//   dinitial_states  : (batch, nheads, headdim, dstate), may be null
struct ChunkScanBwdParams {
  ChunkScanParams fwd;  // out and final_states are unused
  const float* dout;
  const float* dfinal_states;
  float* dx;
  float* ddt;
  float* dA_part;
  float* dB;
  float* dC;
  float* dinitial_states;
};

void chunk_scan_bwd_f32(const ChunkScanBwdParams& p, int num_threads);

}  // namespace mamba_cpu
