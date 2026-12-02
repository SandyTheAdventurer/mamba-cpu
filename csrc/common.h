#pragma once

// Shared by all kernels: inline/SIMD macros, per-ISA wrapping, and the
// vectorizable math helpers.

#include <cmath>
#include <cstdint>
#include <cstring>

// Hot loops are written as always-inline "row" bodies. Each body is wrapped
// once per ISA: a baseline wrapper, and on x86 GCC/Clang an AVX2+FMA wrapper
// selected at runtime. Using per-function target attributes (rather than
// compiling a TU with -mavx2) keeps out-of-line copies of shared inline/template
// code at the baseline ISA, so nothing AVX2 leaks into code run on older CPUs.

#if defined(__GNUC__) || defined(__clang__)
#define MAMBA_INLINE inline __attribute__((always_inline))
#define MAMBA_PRAGMA(x) _Pragma(#x)
#define MAMBA_SIMD MAMBA_PRAGMA(omp simd)
#define MAMBA_SIMD_REDUCE(...) MAMBA_PRAGMA(omp simd reduction(+ : __VA_ARGS__))
#elif defined(_MSC_VER)
#define MAMBA_INLINE __forceinline
#define MAMBA_SIMD
#define MAMBA_SIMD_REDUCE(...)
#else
#define MAMBA_INLINE inline
#define MAMBA_SIMD
#define MAMBA_SIMD_REDUCE(...)
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define MAMBA_X86_DISPATCH 1
#define MAMBA_TARGET_AVX2 __attribute__((target("avx2,fma")))
#else
#define MAMBA_X86_DISPATCH 0
#endif

namespace mamba_cpu {

// True when the AVX2+FMA kernels are selected (see set_cpu_isa).
bool use_avx2();

// Caps the thread count so each thread gets at least work_per_thread units.
inline int clamp_threads(int num_threads, int64_t total_work, int64_t work_per_thread) {
  const int64_t max_useful = total_work / work_per_thread;
  if (max_useful < 1) return 1;
  return num_threads < max_useful ? num_threads : static_cast<int>(max_useful);
}

namespace detail {

// Matches torch.nn.functional.softplus with its default threshold of 20.
MAMBA_INLINE float softplus(float x) { return x <= 20.f ? std::log1p(std::exp(x)) : x; }

MAMBA_INLINE float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

MAMBA_INLINE float bit_cast_float(int32_t bits) {
#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
  return __builtin_bit_cast(float, bits);
#else
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

// Branch-free expf (Cephes-style, ~1-2 ulp) built only from arithmetic and bit
// casts, so loops calling it auto-vectorize.
//
// x must be clamped before range reduction: for huge |x| the reduction loses all
// precision and the polynomial overflows, which turns a decay of ~0 into NaN.
// GCC only vectorizes these float ternaries with -fno-trapping-math (see
// CMakeLists.txt); without it the code is still correct, just scalar. Results
// saturate to ~1e-38 / ~2^127 rather than 0 / inf, and NaN propagates.
MAMBA_INLINE float exp_approx(float x) {
  x = x < -87.f ? -87.f : x;
  x = x > 88.f ? 88.f : x;
  // Round x*log2(e) to nearest via the 1.5*2^23 trick (no rounding intrinsic needed).
  const float fx = (x * 1.44269504088896341f + 12582912.f) - 12582912.f;
  const float r = x - fx * 0.693359375f + fx * 2.12194440e-4f;
  float y = 1.9875691500e-4f;
  y = y * r + 1.3981999507e-3f;
  y = y * r + 8.3334519073e-3f;
  y = y * r + 4.1665795894e-2f;
  y = y * r + 1.6666665459e-1f;
  y = y * r + 5.0000001201e-1f;
  y = y * r * r + r + 1.f;
  return y * bit_cast_float((static_cast<int32_t>(fx) + 127) * (1 << 23));
}
}  // namespace detail

}  // namespace mamba_cpu
