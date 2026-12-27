// Demand loading of missed experts, as a kernel on the compute stream (see miss_loader.py).
//
// The stream alone orders the slot allocation, the copy and the experts computation, without host
// synchronization. The kernel reads the number of misses, the expert ids and the slots from device
// memory, so its launch arguments are fixed and the launch can be captured into a CUDA graph. The
// layout of the pools (pointers, strides, lengths) is resolved and validated in miss_loader.py.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

constexpr int kThreads = 1024;
constexpr int kMaxBanks = 4;
// Rows of blocks along grid.y. Each row handles every kRequestRows-th request.
constexpr int kRequestRows = 8;

// Copy layout in bytes. A bank is one expert parameter (e.g. gate_up_proj, down_proj); the
// pools are parameter-major, so each bank is a contiguous region with its own stride.
struct MissLoadParams {
  const uint8_t* src[kMaxBanks];   // start of the bank in the host pool
  uint8_t* dst[kMaxBanks];         // start of the bank in the device pool
  int64_t nbytes[kMaxBanks];       // bytes per entry
  int64_t src_stride[kMaxBanks];   // bytes between consecutive global expert ids
  int64_t dst_stride[kMaxBanks];   // bytes between consecutive slots
  const int32_t* ids;              // [0, E) global expert ids, [E, 2E) slots, [2E] count
  int32_t num_experts;             // E, the number of experts per layer
};

// Copies the requested experts from the host pool into their slots.
//
// The grid is (nbanks * BPB, min(num_experts, kRequestRows)) blocks of kThreads threads, where BPB
// is the number of blocks per bank. Row blockIdx.y handles the requests blockIdx.y,
// blockIdx.y + gridDim.y, and so on. VT is the unit of transfer: uint4 if everything is 16-byte
// aligned, otherwise uint32_t. Requests without a valid expert or slot are skipped.
template <typename VT, int BPB>
__global__ __launch_bounds__(kThreads) void miss_load_kernel(MissLoadParams p) {
  const int count = p.ids[2 * p.num_experts];

  const int bank = static_cast<int>(blockIdx.x) / BPB;
  const int bank_block = static_cast<int>(blockIdx.x) - bank * BPB;
  const int64_t units = p.nbytes[bank] / static_cast<int64_t>(sizeof(VT));
  constexpr int64_t stride = static_cast<int64_t>(BPB) * kThreads;

  for (int request = static_cast<int>(blockIdx.y); request < count;
       request += static_cast<int>(gridDim.y)) {
    const int32_t expert = p.ids[request];
    if (expert < 0) continue;
    const int32_t slot = p.ids[p.num_experts + request];
    if (slot < 0) continue;

    // The host pool holds all experts, so its offsets exceed the int32 range.
    const auto* src = reinterpret_cast<const VT*>(
        p.src[bank] + static_cast<int64_t>(expert) * p.src_stride[bank]);
    auto* dst = reinterpret_cast<VT*>(
        p.dst[bank] + static_cast<int64_t>(slot) * p.dst_stride[bank]);

    for (int64_t i = static_cast<int64_t>(bank_block) * kThreads + threadIdx.x; i < units;
         i += stride) {
      dst[i] = src[i];
    }
  }
}

template <typename VT, int BPB>
void launch(const MissLoadParams& params, int nbanks, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(nbanks * BPB),
                  static_cast<unsigned>(std::min(params.num_experts, kRequestRows)));
  miss_load_kernel<VT, BPB><<<grid, kThreads, 0, stream>>>(params);
}

template <typename VT>
void launch_bpb(const MissLoadParams& params, int nbanks, int blocks_per_bank,
                cudaStream_t stream) {
  switch (blocks_per_bank) {
    case 4: launch<VT, 4>(params, nbanks, stream); break;
    case 8: launch<VT, 8>(params, nbanks, stream); break;
    case 16: launch<VT, 16>(params, nbanks, stream); break;
    case 32: launch<VT, 32>(params, nbanks, stream); break;
    default:
      TORCH_CHECK(false, "blocks_per_bank must be one of 4, 8, 16, 32, got ",
                  blocks_per_bank);
  }
}

int64_t as_int(py::handle value) { return value.cast<int64_t>(); }

}  // namespace

// Holds the resolved copy layout. Each `launch()` starts one kernel on the current stream.
class MissLoad {
 public:
  MissLoad(const py::sequence& banks, int64_t ids_ptr, int64_t num_experts,
             int64_t blocks_per_bank, int64_t device_index, bool vectorised)
      : nbanks_(static_cast<int>(py::len(banks))),
        blocks_per_bank_(static_cast<int>(blocks_per_bank)),
        device_index_(static_cast<int>(device_index)),
        vectorised_(vectorised) {
    TORCH_CHECK(nbanks_ > 0 && nbanks_ <= kMaxBanks,
                "expected 1..", kMaxBanks, " parameter banks, got ", nbanks_);
    TORCH_CHECK(num_experts > 0 && num_experts <= INT32_MAX,
                "num_experts out of range: ", num_experts);
    TORCH_CHECK(ids_ptr != 0, "ids buffer pointer is null");

    params_.ids = reinterpret_cast<const int32_t*>(ids_ptr);
    params_.num_experts = static_cast<int32_t>(num_experts);

    const int64_t unit = vectorised_ ? 16 : 4;
    for (int i = 0; i < nbanks_; ++i) {
      // (src, dst, nbytes, src_stride, dst_stride) in bytes, as resolved in Python.
      const auto bank = banks[i].cast<py::sequence>();
      TORCH_CHECK(py::len(bank) == 5, "bank ", i, " must be a 5-tuple");
      const int64_t src = as_int(bank[0]);
      const int64_t dst = as_int(bank[1]);
      const int64_t nbytes = as_int(bank[2]);
      const int64_t src_stride = as_int(bank[3]);
      const int64_t dst_stride = as_int(bank[4]);
      TORCH_CHECK(src != 0 && dst != 0, "bank ", i, " has a null pointer");
      TORCH_CHECK(nbytes > 0, "bank ", i, " is empty");
      // A misaligned access inside the kernel would be illegal.
      TORCH_CHECK(src % unit == 0 && dst % unit == 0 && nbytes % unit == 0 &&
                      src_stride % unit == 0 && dst_stride % unit == 0,
                  "bank ", i, " is not ", unit, "-byte aligned");
      params_.src[i] = reinterpret_cast<const uint8_t*>(src);
      params_.dst[i] = reinterpret_cast<uint8_t*>(dst);
      params_.nbytes[i] = nbytes;
      params_.src_stride[i] = src_stride;
      params_.dst_stride[i] = dst_stride;
      bytes_per_request_ += nbytes;
    }
    for (int i = nbanks_; i < kMaxBanks; ++i) {
      params_.src[i] = nullptr;
      params_.dst[i] = nullptr;
      params_.nbytes[i] = 0;
      params_.src_stride[i] = 0;
      params_.dst_stride[i] = 0;
    }

    // Report an invalid value here rather than on the first miss.
    TORCH_CHECK(blocks_per_bank_ == 4 || blocks_per_bank_ == 8 || blocks_per_bank_ == 16 ||
                    blocks_per_bank_ == 32,
                "blocks_per_bank must be one of 4, 8, 16, 32, got ", blocks_per_bank_);
  }

  void launch_load() {
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index_));
    const auto stream = at::cuda::getCurrentCUDAStream(device_index_);
    if (vectorised_) {
      launch_bpb<uint4>(params_, nbanks_, blocks_per_bank_, stream);
    } else {
      launch_bpb<uint32_t>(params_, nbanks_, blocks_per_bank_, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  int64_t bytes_per_request() const { return bytes_per_request_; }
  int64_t num_banks() const { return nbanks_; }
  int64_t blocks_per_bank() const { return blocks_per_bank_; }
  bool vectorised() const { return vectorised_; }

 private:
  MissLoadParams params_{};
  const int nbanks_;
  const int blocks_per_bank_;
  const int device_index_;
  const bool vectorised_;
  int64_t bytes_per_request_ = 0;
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "demand fetch of missed experts, as one kernel on the compute stream";

  py::class_<MissLoad>(m, "MissLoad")
      .def(py::init<const py::sequence&, int64_t, int64_t, int64_t, int64_t, bool>(),
           py::arg("banks"), py::arg("ids_ptr"), py::arg("num_experts"),
           py::arg("blocks_per_bank"), py::arg("device_index"), py::arg("vectorised"))
      .def("launch", &MissLoad::launch_load)
      .def("bytes_per_request", &MissLoad::bytes_per_request)
      .def("num_banks", &MissLoad::num_banks)
      .def("blocks_per_bank", &MissLoad::blocks_per_bank)
      .def("vectorised", &MissLoad::vectorised);
}
