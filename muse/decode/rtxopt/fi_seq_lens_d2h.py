"""Reuse the exact FlashInfer seq_lens CPU copy within one MRV2 metadata build."""

import ast
import hashlib
import inspect
import os
import sys
import textwrap
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

FLAG = "RTXOPT_FI_SEQ_LENS_D2H_COALESCE"
ATTN_UTILS_SHA = "4ff080ab9c815037b53daceae4bd4654b5e9077b02e534bfb86b40f2a0edbe82"
FLASHINFER_SHA = "bcddeeb22deaa9fc0be7d2b237cd139bd8cf4300f34fb54c52d19345e9497997"
SL_ATTN_UTILS_SHA = "8d2419e2df814646f63c1260e1df303ad486a8194d599a371d4d201da3bd393a"
SL_FLASHINFER_SHA = "6fcce47c05e39b87d74b8e2da2197fc2a90ee0b6ac942fe33c6e025f2c63fdb4"
_copy_scope = ContextVar("rtxopt_fa2_seq_lens_d2h", default=None)
_installed = set()


def _validate_source(mod, digest, sl_digest):
    if os.environ.get("RTXOPT_FI_FA2_SPEC") != "1":
        raise RuntimeError(f"{FLAG}=1 requires RTXOPT_FI_FA2_SPEC=1")
    path = Path(mod.__file__)
    if os.environ.get("RTXOPT_SEQLEN_BOUNDS") == "1":
        digest = sl_digest
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"{FLAG}=1 refuses unrecognized pinned source {path}")


def _mark_installed(part):
    _installed.add(part)
    if _installed == {"attn_utils", "flashinfer"}:
        print(f"{FLAG} engaged (pid {os.getpid()}) scope=build_attn_metadata", file=sys.stderr, flush=True)


def _cpu_seq_lens(builder, seq_lens):
    cache = _copy_scope.get()
    if cache is None or builder.use_dcp or not seq_lens.is_cuda:
        return seq_lens.cpu()

    key = (id(seq_lens), tuple(seq_lens.shape))
    item = cache.get(key)
    if item is None:
        # Retain the source object so Python cannot reuse its identity in this scope.
        item = cache[key] = (seq_lens, seq_lens.cpu())
    return item[1]


def _scoped_build(build):
    names = tuple(inspect.signature(build).parameters)
    dcp_args = tuple((names.index(name), name) for name in (
        "dcp_local_seq_lens", "dcp_local_seq_lens_cpu_upper_bound"
    ))

    @wraps(build)
    def scoped(*args, **kwargs):
        dcp = any((args[index] if index < len(args) else kwargs.get(name)) is not None
                  for index, name in dcp_args)
        token = _copy_scope.set(None if dcp else {})
        try:
            return build(*args, **kwargs)
        finally:
            _copy_scope.reset(token)

    return scoped


def _patch_build_method(build):
    source, first_lineno = inspect.getsourcelines(build)
    tree = ast.parse(textwrap.dedent("".join(source)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node) == "common_attn_metadata.seq_lens.cpu()"]
    if len(calls) != 1 or build.__code__.co_freevars or tree.body[0].decorator_list:
        raise RuntimeError(f"{FLAG}=1 refuses unexpected FlashInfer build method")

    call = calls[0]
    seq_lens = call.func.value
    call.func = ast.Name(id="_rtxopt_fa2_cpu_seq_lens", ctx=ast.Load())
    call.args = [ast.Name(id="self", ctx=ast.Load()), seq_lens]
    ast.increment_lineno(tree, first_lineno - 1)
    # Keep the original module globals live for other rtxopt hooks. Only this
    # method's D2H expression changes and its on-disk source identity stays pinned.
    build.__globals__[call.func.id] = _cpu_seq_lens
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), build.__code__.co_filename, "exec"),
         build.__globals__, namespace)
    return wraps(build)(namespace[build.__name__])


def patch_attn_utils(mod):
    _validate_source(mod, ATTN_UTILS_SHA, SL_ATTN_UTILS_SHA)
    mod.build_attn_metadata = _scoped_build(mod.build_attn_metadata)
    _mark_installed("attn_utils")


def patch_flashinfer(mod):
    _validate_source(mod, FLASHINFER_SHA, SL_FLASHINFER_SHA)
    builder = mod.FlashInferMetadataBuilder
    builder.build = _patch_build_method(builder.build)
    _mark_installed("flashinfer")
