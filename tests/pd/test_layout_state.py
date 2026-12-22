import pytest
import torch

from layout import TTLayout
from state_import import gpu_conv_from_tt, gpu_ssm_from_tt, tt_from_gpu


def _layout(**kw):
    return TTLayout(**kw)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_tt_layout_defaults_roundtrip(tp):
    lay = _layout()
    lay.validate()
    assert lay.nkv_local == 2 and lay.nv_local == 24
    assert lay.kv_hf_heads() == [0, 1, 2, 3]
    assert lay.gdn_hf_vheads() == list(range(48))

    torch.manual_seed(0)
    nv, dv, dk = 48, 128, 128
    kd, vd = lay.conv_channels()
    assert (kd, vd) == (16 * 128, 48 * 128)
    ssm = torch.randn(nv, dv, dk, dtype=torch.bfloat16)
    conv = torch.randn(3, kd + kd + vd, dtype=torch.bfloat16)
    recs, convs = tt_from_gpu(ssm, conv, lay)
    assert len(recs) == 2 and len(convs) == 2
    assert tuple(recs[0].shape) == (24, dk, dv)
    assert tuple(convs[0].shape) == (4, 1, kd // 2 + kd // 2 + vd // 2)

    # Concatenating the rank views reconstructs [q_all | k_all | v_all] for the conv rows, and
    # [nv, dv, dk] for the recurrent state.
    ssm_parts, q_parts, k_parts, v_parts = [], [], [], []
    for rank in range(tp):
        got_ssm = gpu_ssm_from_tt(recs, lay, tp, rank)
        assert tuple(got_ssm.shape) == (nv // tp, dv, dk)
        ssm_parts.append(got_ssm)
        got_conv = gpu_conv_from_tt(convs, lay, tp, rank)
        assert tuple(got_conv.shape) == (3, (kd + kd + vd) // tp)
        q_parts.append(got_conv[:, : kd // tp])
        k_parts.append(got_conv[:, kd // tp: 2 * kd // tp])
        v_parts.append(got_conv[:, 2 * kd // tp:])
    assert torch.equal(torch.cat(ssm_parts, dim=0), ssm)
    assert torch.equal(torch.cat(q_parts, dim=1), conv[:, :kd])
    assert torch.equal(torch.cat(k_parts, dim=1), conv[:, kd:2 * kd])
    assert torch.equal(torch.cat(v_parts, dim=1), conv[:, 2 * kd:])


def test_rec_axes_vk_is_not_transposed():
    lay = _layout(rec_axes="vk")
    lay.validate()
    torch.manual_seed(1)
    ssm = torch.randn(48, 128, 128, dtype=torch.bfloat16)
    conv = torch.zeros(3, 10240, dtype=torch.bfloat16)
    recs, convs = tt_from_gpu(ssm, conv, lay)
    got = gpu_ssm_from_tt(recs, lay, 1, 0)
    assert torch.equal(got, ssm)


def test_layout_rejects_bad_config():
    with pytest.raises(ValueError):
        _layout(kv_heads=3).validate()
    with pytest.raises(ValueError):
        _layout(conv_rows=(0, 1)).validate()
    with pytest.raises(ValueError):
        _layout(rec_axes="bad").validate()
    with pytest.raises(ValueError):
        TTLayout.from_config({"unknown": 1})
