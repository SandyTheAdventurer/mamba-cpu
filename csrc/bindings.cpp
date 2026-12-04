#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "decode.h"
#include "selective_scan.h"
#include "ssd.h"

namespace nb = nanobind;

// Tensors cross the boundary as raw data pointers (0 = None). The Python side
// guarantees dtype, contiguity and shapes; see mamba_cpu/ops.
template <typename T>
static T* as_ptr(uintptr_t p) {
  return reinterpret_cast<T*>(p);
}

template <size_t K>
static void take(const std::vector<int64_t>& v, size_t& pos, int64_t (&dst)[K]) {
  for (size_t k = 0; k < K; ++k) dst[k] = v.at(pos++);
}

NB_MODULE(_C, m) {
  m.doc() = "mamba_cpu native kernels";

  m.def("cpu_isa", &mamba_cpu::cpu_isa);
  m.def("set_cpu_isa", &mamba_cpu::set_cpu_isa, nb::arg("name"));

  m.def(
      "selective_scan_fwd_f32",
      [](uintptr_t u, uintptr_t delta, uintptr_t A, uintptr_t B, uintptr_t C, uintptr_t D,
         uintptr_t z, uintptr_t delta_bias, uintptr_t out, uintptr_t last_state, int64_t batch,
         int64_t dim, int64_t seqlen, int64_t dstate, int64_t ngroups, bool delta_softplus,
         int num_threads) {
        mamba_cpu::SelectiveScanParams p{
            as_ptr<const float>(u),          as_ptr<const float>(delta),
            as_ptr<const float>(A),          as_ptr<const float>(B),
            as_ptr<const float>(C),          as_ptr<const float>(D),
            as_ptr<const float>(z),          as_ptr<const float>(delta_bias),
            as_ptr<float>(out),              as_ptr<float>(last_state),
            batch,                           dim,
            seqlen,                          dstate,
            ngroups,                         delta_softplus,
        };
        nb::gil_scoped_release release;
        mamba_cpu::selective_scan_fwd_f32(p, num_threads);
      },
      nb::arg("u"), nb::arg("delta"), nb::arg("A"), nb::arg("B"), nb::arg("C"), nb::arg("D"),
      nb::arg("z"), nb::arg("delta_bias"), nb::arg("out"), nb::arg("last_state"),
      nb::arg("batch"), nb::arg("dim"), nb::arg("seqlen"), nb::arg("dstate"),
      nb::arg("ngroups"), nb::arg("delta_softplus"), nb::arg("num_threads"));

  m.def(
      "selective_scan_bwd_f32",
      [](uintptr_t u, uintptr_t delta, uintptr_t A, uintptr_t B, uintptr_t C, uintptr_t D,
         uintptr_t z, uintptr_t delta_bias, uintptr_t dout, uintptr_t dlast_state, uintptr_t du,
         uintptr_t ddelta, uintptr_t dA_part, uintptr_t dB, uintptr_t dC, uintptr_t dD_part,
         uintptr_t dz, uintptr_t ddelta_bias_part, int64_t batch, int64_t dim, int64_t seqlen,
         int64_t dstate, int64_t ngroups, bool delta_softplus, int num_threads) {
        mamba_cpu::SelectiveScanBwdParams p{
            {
                as_ptr<const float>(u),   as_ptr<const float>(delta),
                as_ptr<const float>(A),   as_ptr<const float>(B),
                as_ptr<const float>(C),   as_ptr<const float>(D),
                as_ptr<const float>(z),   as_ptr<const float>(delta_bias),
                nullptr,                  nullptr,
                batch,                    dim,
                seqlen,                   dstate,
                ngroups,                  delta_softplus,
            },
            as_ptr<const float>(dout),
            as_ptr<const float>(dlast_state),
            as_ptr<float>(du),
            as_ptr<float>(ddelta),
            as_ptr<float>(dA_part),
            as_ptr<float>(dB),
            as_ptr<float>(dC),
            as_ptr<float>(dD_part),
            as_ptr<float>(dz),
            as_ptr<float>(ddelta_bias_part),
        };
        nb::gil_scoped_release release;
        mamba_cpu::selective_scan_bwd_f32(p, num_threads);
      },
      nb::arg("u"), nb::arg("delta"), nb::arg("A"), nb::arg("B"), nb::arg("C"), nb::arg("D"),
      nb::arg("z"), nb::arg("delta_bias"), nb::arg("dout"), nb::arg("dlast_state"),
      nb::arg("du"), nb::arg("ddelta"), nb::arg("dA_part"), nb::arg("dB"), nb::arg("dC"),
      nb::arg("dD_part"), nb::arg("dz"), nb::arg("ddelta_bias_part"), nb::arg("batch"),
      nb::arg("dim"), nb::arg("seqlen"), nb::arg("dstate"), nb::arg("ngroups"),
      nb::arg("delta_softplus"), nb::arg("num_threads"));

  // ptrs: state, x, dt, A, B, C, D, z, dt_bias, out
  // ints: batch, nheads, headdim, dstate, ngroups, then strides of
  //       x(3) dt(3) z(3) A(3) B(2) C(2) D(2) dt_bias(2)
  m.def(
      "selective_state_update_f32",
      [](const std::vector<uintptr_t>& ptrs, const std::vector<int64_t>& ints, bool dt_softplus,
         int num_threads) {
        if (ptrs.size() != 10 || ints.size() != 25) throw std::invalid_argument("bad arg count");
        mamba_cpu::StateUpdateParams p{};
        p.state = as_ptr<float>(ptrs[0]);
        p.x = as_ptr<const float>(ptrs[1]);
        p.dt = as_ptr<const float>(ptrs[2]);
        p.A = as_ptr<const float>(ptrs[3]);
        p.B = as_ptr<const float>(ptrs[4]);
        p.C = as_ptr<const float>(ptrs[5]);
        p.D = as_ptr<const float>(ptrs[6]);
        p.z = as_ptr<const float>(ptrs[7]);
        p.dt_bias = as_ptr<const float>(ptrs[8]);
        p.out = as_ptr<float>(ptrs[9]);
        size_t pos = 0;
        p.batch = ints[pos++];
        p.nheads = ints[pos++];
        p.headdim = ints[pos++];
        p.dstate = ints[pos++];
        p.ngroups = ints[pos++];
        take(ints, pos, p.x_s);
        take(ints, pos, p.dt_s);
        take(ints, pos, p.z_s);
        take(ints, pos, p.A_s);
        take(ints, pos, p.B_s);
        take(ints, pos, p.C_s);
        take(ints, pos, p.D_s);
        take(ints, pos, p.dt_bias_s);
        p.dt_softplus = dt_softplus;
        nb::gil_scoped_release release;
        mamba_cpu::selective_state_update_f32(p, num_threads);
      },
      nb::arg("ptrs"), nb::arg("ints"), nb::arg("dt_softplus"), nb::arg("num_threads"));

  // ptrs: x, conv_state, weight, bias, out
  // ints: batch, dim, seqlen, state_len, width, then strides of x(3) weight(2) bias(1)
  m.def(
      "causal_conv1d_update_f32",
      [](const std::vector<uintptr_t>& ptrs, const std::vector<int64_t>& ints, bool silu,
         int num_threads) {
        if (ptrs.size() != 5 || ints.size() != 11) throw std::invalid_argument("bad arg count");
        mamba_cpu::ConvUpdateParams p{};
        p.x = as_ptr<const float>(ptrs[0]);
        p.conv_state = as_ptr<float>(ptrs[1]);
        p.weight = as_ptr<const float>(ptrs[2]);
        p.bias = as_ptr<const float>(ptrs[3]);
        p.out = as_ptr<float>(ptrs[4]);
        size_t pos = 0;
        p.batch = ints[pos++];
        p.dim = ints[pos++];
        p.seqlen = ints[pos++];
        p.state_len = ints[pos++];
        p.width = ints[pos++];
        take(ints, pos, p.x_s);
        take(ints, pos, p.weight_s);
        p.bias_s = ints[pos++];
        p.silu = silu;
        nb::gil_scoped_release release;
        mamba_cpu::causal_conv1d_update_f32(p, num_threads);
      },
      nb::arg("ptrs"), nb::arg("ints"), nb::arg("silu"), nb::arg("num_threads"));

  // ptrs: x, dt, A, B, C, initial_states, seq_idx, out, final_states
  // ints: batch, seqlen, nheads, headdim, dstate, ngroups
  m.def(
      "chunk_scan_fwd_f32",
      [](const std::vector<uintptr_t>& ptrs, const std::vector<int64_t>& ints, int num_threads) {
        if (ptrs.size() != 9 || ints.size() != 6) throw std::invalid_argument("bad arg count");
        mamba_cpu::ChunkScanParams p{
            as_ptr<const float>(ptrs[0]),   as_ptr<const float>(ptrs[1]),
            as_ptr<const float>(ptrs[2]),   as_ptr<const float>(ptrs[3]),
            as_ptr<const float>(ptrs[4]),   as_ptr<const float>(ptrs[5]),
            as_ptr<const int64_t>(ptrs[6]), as_ptr<float>(ptrs[7]),
            as_ptr<float>(ptrs[8]),         ints[0],
            ints[1],                        ints[2],
            ints[3],                        ints[4],
            ints[5],
        };
        nb::gil_scoped_release release;
        mamba_cpu::chunk_scan_fwd_f32(p, num_threads);
      },
      nb::arg("ptrs"), nb::arg("ints"), nb::arg("num_threads"));

  // ptrs: x, dt, A, B, C, initial_states, seq_idx, dout, dfinal_states,
  //       dx, ddt, dA_part, dB, dC, dinitial_states
  // ints: batch, seqlen, nheads, headdim, dstate, ngroups
  m.def(
      "chunk_scan_bwd_f32",
      [](const std::vector<uintptr_t>& ptrs, const std::vector<int64_t>& ints, int num_threads) {
        if (ptrs.size() != 15 || ints.size() != 6) throw std::invalid_argument("bad arg count");
        mamba_cpu::ChunkScanBwdParams p{
            {
                as_ptr<const float>(ptrs[0]),   as_ptr<const float>(ptrs[1]),
                as_ptr<const float>(ptrs[2]),   as_ptr<const float>(ptrs[3]),
                as_ptr<const float>(ptrs[4]),   as_ptr<const float>(ptrs[5]),
                as_ptr<const int64_t>(ptrs[6]), nullptr,
                nullptr,                        ints[0],
                ints[1],                        ints[2],
                ints[3],                        ints[4],
                ints[5],
            },
            as_ptr<const float>(ptrs[7]),
            as_ptr<const float>(ptrs[8]),
            as_ptr<float>(ptrs[9]),
            as_ptr<float>(ptrs[10]),
            as_ptr<float>(ptrs[11]),
            as_ptr<float>(ptrs[12]),
            as_ptr<float>(ptrs[13]),
            as_ptr<float>(ptrs[14]),
        };
        nb::gil_scoped_release release;
        mamba_cpu::chunk_scan_bwd_f32(p, num_threads);
      },
      nb::arg("ptrs"), nb::arg("ints"), nb::arg("num_threads"));
}
