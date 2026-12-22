import pytest

import policy


def test_tt_prefix_floor():
    assert policy.tt_prefix(0) == 0
    assert policy.tt_prefix(2047) == 0
    assert policy.tt_prefix(2048) == 2048
    assert policy.tt_prefix(10000) == 8192


def test_export_prefix_modes():
    assert policy.export_prefix(5000, "held") == 4096
    assert policy.export_prefix(5000, "session", "session") == 4096
    assert policy.export_prefix(5000, "session", "other") == 0
    assert policy.export_prefix(5000, "full") == 0
    assert policy.export_prefix(5000, "delta") == 0
    with pytest.raises(ValueError):
        policy.export_prefix(5000, "bogus")


def test_delta_prefix_floor_and_margin():
    assert policy.delta_prefix(0, 10000) == 0
    assert policy.delta_prefix(5000, 10000, margin=832) == 4096
    assert policy.delta_prefix(5000, 10000, margin=2144) == 2048
    assert policy.delta_prefix(100000, 10000, margin=832) == 8192


def test_handoff_n_modes():
    assert policy.handoff_n(10000, "n1") == 9999
    assert policy.handoff_n(10000, "boundary", min_tail=0) == 8192
    assert policy.handoff_n(10000, "boundary", min_tail=2048) == 6144
    assert policy.handoff_n(10000, "ckpt", ckpt_block=832) == policy.rtx_checkpoint(10000, 832)
    with pytest.raises(ValueError):
        policy.handoff_n(10000, "bogus")


def test_decide():
    assert policy.decide(10000, 0, threshold=8192, tt_enabled=True) == ("tt", "above-threshold")
    assert policy.decide(10000, 0, threshold=8192, tt_enabled=False) == ("rtx", "tt-handoff-off")
    assert policy.decide(1000, 0, threshold=8192, tt_enabled=True) == ("rtx", "below-threshold")
    assert policy.decide(10000, 0, threshold=8192, tt_enabled=True, client_kv=True) == (
        "rtx", "client-kv_transfer_params")
