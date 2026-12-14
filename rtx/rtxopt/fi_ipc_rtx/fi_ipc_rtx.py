"""JIT build of the FlashInfer PCIe-IPC all-reduce with the rtx-attn-ar-20261107 kStagger variant (= 4).

pcie_ipc_all_reduce_rtx.{cu,cuh} are copies of flashinfer 0.7.0.post1 data/csrc/pcie_ipc_all_reduce.cu and
data/include/flashinfer/comm/pcie_ipc_all_reduce.cuh with (a) the namespace renamed pcie_ipc -> pcie_ipc_rtx,
(b) Variant::kStagger = 4 (world_size 4 only): the barrier-free sentinel 2-shot of kStaged with neighbour-ordered
pushes; (c) Variant::kLeaf0 = 5 (world_size 4 only): Argon's STAGED_LEAF0_PIPE, rank 0 owns nothing (see the
kernel comments); (d) rtx-night-ar-20261108: Variant::kPace* = 6..11 (world_size 4 only), kStagedRing with each full
4-rank barrier replaced by one point-to-point pacing credit per pass, bit-identical to kStagedRing (see
ipc_rsag_pace_push_param_kernel). Variants 0..3 are byte-for-byte the stock kernels.

install() makes flashinfer.comm.pcie_ipc_ar.get_pcie_ipc_comm_module() return this module, so a
PcieIpcAllReduceWorkspace created afterwards (init, workspace size, all_reduce) runs entirely on it; pass
IpcLaunchConfig(blocks, threads, STAGGER) to ws.all_reduce(x, config=...) to reach the new kernel. Call install()
before the first workspace is created and never mix stock and rtx workspaces in one process.

Build (no GPU needed): CUDA_VISIBLE_DEVICES= FLASHINFER_CUDA_ARCH_LIST=8.6 python -c 'import fi_ipc_rtx; fi_ipc_rtx.build()'

rtx-ar-q8 (lever RTXOPT_AR_Q8): install(q8=True) uses a SEPARATE prebuilt module instead, pcie_ipc_comm_rtx_pace_q8_v1
(pcie_ipc_all_reduce_rtx_q8.{cu,cuh}: every variant above plus Q8 = {PACE_Q8: 12, PACE_Q8AG: 13}). It is built on the
dev host by build-q8.sh and shipped as prebuilt/pcie_ipc_comm_rtx_pace_q8_v1.so + .so.sha256 (or RTXOPT_AR_Q8_SO);
it is never JIT-built, so a card host never compiles it, and a missing or sha-mismatching .so fails closed. The
served JIT module above and its sources are untouched by the q8 lever.
"""
import functools
import os
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
STAGGER = 4
LEAF0 = 5
# rtx-night-ar-20261108: kStagedRing with point-to-point pacing credits (relaxed / release / relaxed + lead L/8).
PACE = {"PACE": 6, "PACE_REL": 7, "PACE_L2": 8, "PACE_L3": 9, "PACE_L4": 10, "PACE_L6": 11}
NAME = "pcie_ipc_comm_rtx_pace_v1"
# rtx-ar-q8: int8-wire kPaceRel variants, only in the prebuilt q8 module.
Q8 = {"PACE_Q8": 12, "PACE_Q8AG": 13}
NAME_Q8 = "pcie_ipc_comm_rtx_pace_q8_v1"


@functools.cache
def build():
    from flashinfer.jit.core import gen_jit_spec
    spec = gen_jit_spec(NAME, [os.path.join(HERE, "pcie_ipc_all_reduce_rtx.cu")], extra_include_paths=[HERE])
    return spec.build_and_load()


def q8_so_path():
    return os.environ.get("RTXOPT_AR_Q8_SO", "").strip() or os.path.join(HERE, "prebuilt", NAME_Q8 + ".so")


@functools.cache
def load_q8():
    """Load the prebuilt q8 module; verify its sha256 against <so>.sha256 (fail closed, never JIT)."""
    import hashlib
    so = q8_so_path()
    if not os.path.isfile(so) or not os.path.isfile(so + ".sha256"):
        raise RuntimeError(f"RTXOPT_AR_Q8: prebuilt {so} (+ .sha256) missing; build it on the dev host with "
                           f"fi_ipc_rtx/build-q8.sh (never on a card host)")
    want = open(so + ".sha256").read().split()[0]
    got = hashlib.sha256(open(so, "rb").read()).hexdigest()
    if got != want:
        raise RuntimeError(f"RTXOPT_AR_Q8: {so} sha256 {got} != {want} recorded in {so}.sha256")
    import tvm_ffi
    return tvm_ffi.load_module(so), got


def _wrap(m):
    return SimpleNamespace(
        workspace_size=lambda world_size, max_numel, elem_size, max_blocks: m.pcie_ipc_workspace_size(
            world_size, max_numel, elem_size, max_blocks),
        init=lambda ipc_ptrs, rank, max_numel, elem_size, max_blocks: m.pcie_ipc_init(
            ipc_ptrs, rank, max_numel, elem_size, max_blocks),
        dispose=lambda handle: m.pcie_ipc_dispose(handle),
        all_reduce=lambda handle, inp, out, blocks, threads, variant, enable_pdl: m.pcie_ipc_all_reduce(
            handle, inp, out, blocks, threads, variant, enable_pdl),
    )


@functools.cache
def get_module():
    return _wrap(build())


@functools.cache
def get_module_q8():
    return _wrap(load_q8()[0])


def install(q8=False):
    import flashinfer.comm.pcie_ipc_ar as ar
    ar.get_pcie_ipc_comm_module = get_module_q8 if q8 else get_module
    return ar.get_pcie_ipc_comm_module()
