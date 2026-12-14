"""CPU KV offloading spec for the RTX host tier, without /dev/shm (pd-r3).

vLLM 0.32's CPUOffloadingSpec puts the host KV tier of a CUDA engine in one mmap shared by the workers at
/dev/shm/vllm_offload_<engine>.mmap. On decode host /dev/shm is off limits. This spec keeps everything else and turns
that off, so each TP worker allocates its own pinned host tensor (vLLM's tensor path, used for num_chunks == 0 and
non-CUDA platforms). Replicated-layout dedup needs the shared region and is therefore off; this model has no MLA
anyway.

Use via OffloadingConnector extra config:
    {"spec_name": "PrivateCPUOffloadingSpec", "spec_module_path": "private_cpu_offload", "cpu_bytes_to_use": N}
"""

import logging

from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

log = logging.getLogger("pd.offload")


class PrivateCPUOffloadingSpec(CPUOffloadingSpec):
    def _uses_shared_region(self) -> bool:
        return False

    def create_worker(self, kv_caches):
        w = super().create_worker(kv_caches)
        log.warning("PD_PRIVATE_CPU_OFFLOAD engaged: %d chunks x %d bytes per worker, pinned, no /dev/shm",
                    self.num_chunks, self.cpu_page_size_per_worker)
        return w
