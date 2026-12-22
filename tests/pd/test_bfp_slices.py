import bfp_unpack as B


def test_tile_constants():
    assert B.TILE_BYTES == {"bfp8_b": 1088, "bfp4_b": 576}
    assert B.TILE_WORDS == {"bfp8_b": 272, "bfp4_b": 144}
    assert B.k8b4_content_bytes(256) == 256 + 128 + 16


def test_frame_slices_cover_local_heads_and_token_range():
    # One block, 2 local heads, head_dim 256, bfp8_b; rank holds local head 1 only,
    # and wants tokens [10, 80) of block 0.
    slices = B.frame_slices(
        fmt="bfp8_b", tt_block=2048, block_id=0, head_dim=256, nkv_local=2,
        local_heads={1: 3}, t_lo=10, t_hi=80,
    )
    assert len(slices) == 1
    off, nbytes, tok0, gh = slices[0]
    # rows 0..2 of the tile-row range (ceil(80/32)=3), head 1 starts at row 2048/32=64
    rows_per_head = 2048 // 32
    n_tc = 256 // 32
    tb = B.TILE_BYTES["bfp8_b"]
    assert tok0 == 0
    assert off == (1 * rows_per_head) * n_tc * tb
    assert nbytes == 3 * n_tc * tb
    assert gh == 3


def test_frame_slices_empty_outside_range():
    assert B.frame_slices(
        fmt="bfp4_b", tt_block=2048, block_id=1, head_dim=256, nkv_local=2,
        local_heads={0: 0}, t_lo=0, t_hi=2048,
    ) == []


def _unit_tile(fmt: str) -> "np.ndarray":
    """One 32x32 tile whose 1024 values are all 1.0 (exponent 127, sign-magnitude code 1)."""
    import numpy as np

    W = B.FMT_W[fmt]
    bits = W + 1
    per = 32 // bits
    code = 1 << (W - 1)  # mag for 1.0 at exponent 127
    lane = 0
    for k in range(per):
        lane |= code << (bits * k)
    words = [0x7F7F7F7F] * 16 + [lane] * (B.TILE_WORDS[fmt] - 16)
    return np.asarray(words, dtype=np.uint32)


def test_unpack_tiles_roundtrip_both_formats():
    import numpy as np

    for fmt in ("bfp8_b", "bfp4_b"):
        out = B.unpack_tiles(_unit_tile(fmt), 32, 32, fmt)
        assert out.shape == (32, 32) and out.dtype == np.float32
        assert np.array_equal(out, np.ones((32, 32), dtype=np.float32))


def test_reference_frame_to_paged_uses_local_unpack():
    import numpy as np

    words = _unit_tile("bfp8_b")
    cache = np.zeros((4, 2, 32, 64), dtype=np.uint8)
    B.reference_frame_to_paged(
        words, "bfp8_b", tt_block=32, block_id=0, nkv_local=1, head_dim=32,
        local_heads={0: 1}, kv=0, cache=cache, block_table=[2], block_size=32,
        t_lo=0, t_hi=32,
    )
    want = B.fp8_reference(np.ones((32, 32), dtype=np.float32), 1.0)
    assert np.array_equal(cache[2, 1, :, :32], want)
    assert not cache[2, 1, :, 32:].any()
