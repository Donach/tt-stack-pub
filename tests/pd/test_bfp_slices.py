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
