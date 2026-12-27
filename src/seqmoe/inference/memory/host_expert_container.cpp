// Native helper for host_expert_container.py that returns the device-visible address of the pinned
// host pool. torch.cuda.cudart() does not expose cudaHostGetDevicePointer.

#include <torch/extension.h>

#include <cuda_runtime_api.h>

#include <cstdint>

// Returns the device address of a host allocation, or 0 if it has no device mapping. In that case
// the CUDA error is cleared, not raised.
int64_t pinned_device_pointer(int64_t host_ptr) {
  void* alias = nullptr;
  const cudaError_t status =
      cudaHostGetDevicePointer(&alias, reinterpret_cast<void*>(host_ptr), 0);
  if (status != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return reinterpret_cast<int64_t>(alias);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "native helpers for the seqmoe expert containers";

  m.def("pinned_device_pointer", &pinned_device_pointer, py::arg("host_ptr"),
        "device-visible alias of a host pointer, 0 if it is not mapped");
}
