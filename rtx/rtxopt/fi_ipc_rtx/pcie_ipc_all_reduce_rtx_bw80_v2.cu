#include <tvm/ffi/container/array.h>
#include <cstdint>
#include "pcie_ipc_all_reduce_rtx_bw80_v2.cuh"
#include "tvm_ffi_utils.h"

namespace fi = flashinfer::comm::pcie_ipc_rtx;
using tvm::ffi::Array;
using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

namespace {
struct PcieIpcHandle {
  fi::PeerViews views;
  fi::WorkspaceLayout layout;
  int rank;
  int world_size;
  int max_blocks;
  int64_t max_numel;
  int elem_size;
};
}  // namespace

int64_t pcie_ipc_workspace_size(int64_t world_size, int64_t max_numel, int64_t elem_size, int64_t max_blocks) {
  return fi::workspace_size(static_cast<int>(world_size), max_numel, static_cast<int>(elem_size),
                            static_cast<int>(max_blocks));
}

fptr_t pcie_ipc_init(Array<fptr_t> ipc_ptrs, int64_t rank, int64_t max_numel, int64_t elem_size, int64_t max_blocks) {
  const int world_size = static_cast<int>(ipc_ptrs.size());
  int64_t ptrs[fi::kMaxWorldSize];
  for (int i = 0; i < world_size; ++i) ptrs[i] = ipc_ptrs[i];
  auto* handle = new PcieIpcHandle();
  handle->layout = fi::compute_workspace_layout(world_size, max_numel, static_cast<int>(elem_size),
                                                static_cast<int>(max_blocks));
  handle->views = fi::make_peer_views(ptrs, world_size, static_cast<int>(rank), handle->layout);
  handle->rank = static_cast<int>(rank);
  handle->world_size = world_size;
  handle->max_blocks = static_cast<int>(max_blocks);
  handle->max_numel = max_numel;
  handle->elem_size = static_cast<int>(elem_size);
  cudaError_t err = cudaMemset(reinterpret_cast<void*>(ptrs[rank]), 0, handle->layout.total_bytes);
  if (err != cudaSuccess) {
    delete handle;
    TVM_FFI_LOG_AND_THROW(RuntimeError) << "cudaMemset failed: " << cudaGetErrorString(err);
  }
  return reinterpret_cast<fptr_t>(handle);
}

void pcie_ipc_dispose(fptr_t handle) { delete reinterpret_cast<PcieIpcHandle*>(handle); }

void pcie_ipc_all_reduce(fptr_t handle, TensorView inp, TensorView out, int64_t blocks,
                         int64_t threads, int64_t variant, bool enable_pdl) {
  auto* h = reinterpret_cast<PcieIpcHandle*>(handle);
  ffi::CUDADeviceGuard device_guard(inp.device().device_id);
  auto stream = get_stream(inp.device());
  const int64_t numel = inp.numel();
  TVM_FFI_ICHECK(variant >= 0 && variant < fi::kVariantCountBw80V2) << "bad variant " << variant;
  cudaError_t err = cudaSuccess;
  switch (encode_dlpack_dtype(out.dtype())) {
    case bfloat16_code:
      err = fi::all_reduce_bw80_v2<nv_bfloat16>(static_cast<const nv_bfloat16*>(inp.data_ptr()),
                                             static_cast<nv_bfloat16*>(out.data_ptr()), numel, h->views,
                                             h->rank, h->world_size, h->max_blocks, h->max_numel,
                                             static_cast<int>(blocks), static_cast<int>(threads),
                                             static_cast<int>(variant), enable_pdl, stream);
      break;
    case float16_code:
      err = fi::all_reduce_bw80_v2<half>(static_cast<const half*>(inp.data_ptr()),
                                      static_cast<half*>(out.data_ptr()), numel, h->views,
                                      h->rank, h->world_size, h->max_blocks, h->max_numel,
                                      static_cast<int>(blocks), static_cast<int>(threads),
                                      static_cast<int>(variant), enable_pdl, stream);
      break;
    default:
      TVM_FFI_LOG_AND_THROW(NotImplementedError) << "only bf16/fp16 supported";
  }
  if (err != cudaSuccess) {
    TVM_FFI_LOG_AND_THROW(RuntimeError) << "all_reduce_bw80 failed: " << cudaGetErrorString(err);
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_workspace_size, pcie_ipc_workspace_size);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_init, pcie_ipc_init);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_dispose, pcie_ipc_dispose);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(pcie_ipc_all_reduce, pcie_ipc_all_reduce);
