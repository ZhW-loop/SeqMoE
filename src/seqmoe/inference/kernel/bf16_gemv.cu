// Computes y = W x + b for a single vector, with a row-major BF16 matrix W of shape [N, K] (see
// register_bf16_gemv.py).
//
// The run time is dominated by reading W from device memory, so the kernel keeps many wide loads in
// flight: it uses small blocks, one warp per output row and 16-byte loads. The products are
// accumulated in fp32, and only the result is rounded to BF16.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kWarpsPerBlock = 2;
constexpr int kThreads = 32 * kWarpsPerBlock;
// Number of BF16 values per 16-byte load.
constexpr int kValuesPerLoad = 8;

// Convert the lower and the upper BF16 value of a 32-bit word to fp32.
__device__ __forceinline__ float low(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float high(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

__device__ __forceinline__ uint16_t to_bf16(float v) {
  const __nv_bfloat16 h = __float2bfloat16_rn(v);
  return *reinterpret_cast<const uint16_t*>(&h);
}

__global__ void __launch_bounds__(kThreads) bf16_gemv_kernel(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x, const uint16_t* __restrict__ b,
    uint16_t* __restrict__ y, int n, int k) {
  const int row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + static_cast<int>(threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= n) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(row) * k);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x);
  float acc = 0.f;
  for (int i = lane; i < k / kValuesPerLoad; i += 32) {
    const uint4 xv = x_vec[i];
    const uint4 wv = w_row[i];
    const uint32_t xs[4] = {xv.x, xv.y, xv.z, xv.w};
    const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc = fmaf(low(ws[j]), low(xs[j]), acc);
      acc = fmaf(high(ws[j]), high(xs[j]), acc);
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, offset);
  if (lane == 0) {
    if (b != nullptr) acc += low(b[row]);
    y[row] = to_bf16(acc);
  }
}

// Returns the data pointer of a BF16 tensor, after checking its layout and alignment.
uint16_t* bf16_ptr(const at::Tensor& t) {
  TORCH_CHECK(t.scalar_type() == at::kBFloat16 && t.is_contiguous(), "expected a contiguous bf16 tensor");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % sizeof(uint4) == 0, "expected 16-byte alignment");
  return static_cast<uint16_t*>(t.data_ptr());
}

}  // namespace

void bf16_gemv(const at::Tensor& x, const at::Tensor& weight, const c10::optional<at::Tensor>& bias,
               const at::Tensor& out) {
  TORCH_CHECK(weight.dim() == 2, "weight must be a matrix");
  const int64_t n = weight.size(0), k = weight.size(1);
  TORCH_CHECK(x.numel() == k && out.numel() == n, "x and out must hold one vector each");
  TORCH_CHECK(k % kValuesPerLoad == 0, "the input size must be a multiple of ", kValuesPerLoad);
  TORCH_CHECK(!bias.has_value() || bias->numel() == n, "bias must hold one value per output");

  const c10::cuda::CUDAGuard guard(weight.device());
  const dim3 grid(static_cast<unsigned>((n + kWarpsPerBlock - 1) / kWarpsPerBlock));
  bf16_gemv_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      bf16_ptr(weight), bf16_ptr(x), bias.has_value() ? bf16_ptr(*bias) : nullptr, bf16_ptr(out),
      static_cast<int>(n), static_cast<int>(k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("bf16_gemv", &bf16_gemv); }
