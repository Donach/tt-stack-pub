import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import prepare


class PreparationTests(unittest.TestCase):
    def test_dry_run_does_not_create_root(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "new"
            self.assertEqual(0, prepare.main(["--root", str(root), "--dry-run", "--side", "tt"]))
            self.assertFalse(root.exists())

    def test_check_does_not_download(self):
        with tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(ValueError, "Missing or empty checkpoint"):
                prepare.main(["--root", work, "--check", "--side", "tt"])
            self.assertEqual([], list(Path(work).iterdir()))

    def test_check_refuses_an_unmarked_derived_checkpoint(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            with self.assertRaisesRegex(ValueError, "current conversion recipe"):
                prepare.check_derived(root, root, False)

    def test_checkpoint_publish_is_atomic(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "weights"

            def fail(staging):
                (staging / "partial").touch()
                raise ValueError("failed conversion")

            with self.assertRaisesRegex(ValueError, "failed conversion"):
                prepare.staged_dir(path, fail)
            self.assertEqual([], list(Path(work).iterdir()))
            prepare.staged_dir(path, lambda staging: (staging / "done").touch())
            self.assertEqual(["done"], [file.name for file in path.iterdir()])

    def test_tensor_header_refuses_truncated_checkpoint(self):
        with tempfile.TemporaryDirectory() as work:
            shard = Path(work) / "model.safetensors"
            header = json.dumps({"a": {"dtype": "BF16", "data_offsets": [0, 2]}}).encode()
            shard.write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0")
            self.assertEqual(["a"], list(prepare.tensor_header(shard)))
            shard.write_bytes(shard.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "size disagrees"):
                prepare.tensor_header(shard)

    def test_hybrid_quantizes_only_attention_output_and_mlp(self):
        for operator in ("self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            self.assertTrue(prepare.assistant_quantized(f"layers.2.{operator}"))
        for stem in ("fc", "layers.2.self_attn.q_proj", "layers.2.self_attn.v_proj",
                     "layers.2.self_attn.k_proj", "layers.2.attention_conv.kernel_projection"):
            self.assertFalse(prepare.assistant_quantized(stem))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "requires the RTX conversion dependencies")
class ConversionTests(unittest.TestCase):
    def test_packed_nibbles_and_gptq_group_boundaries(self):
        import torch
        packed = torch.full((8, 128), 0x7F, dtype=torch.uint8)
        scale = torch.full((8, 1), 0.5, dtype=torch.float16)
        offset = torch.full((8, 1), -0.5, dtype=torch.float16)
        values = prepare.dequantize(torch, packed, scale, offset, "cpu")
        self.assertEqual([7.25, 3.25] * 2, values[0, :4].tolist())
        target = prepare.quantize(torch, values, assistant=False)
        assistant = prepare.quantize(torch, values, assistant=True)
        self.assertEqual((32, 8), tuple(target["qweight"].shape))
        self.assertEqual(0xBFBFBFBF, int(target["qweight"][0, 0]) & 0xFFFFFFFF)
        self.assertEqual(0x88888888, int(target["qzeros"][0, 0]) & 0xFFFFFFFF)
        self.assertEqual(0x77777777, int(assistant["qzeros"][0, 0]))
        self.assertEqual([0, 1], target["g_idx"][127:129].tolist())

    def test_scale_retains_cuda_reciprocal_rounding(self):
        import torch
        values = torch.zeros((8, 128), dtype=torch.float32)
        values[:, -1] = 1.46160888671875
        result = prepare.quantize(torch, values, assistant=False)
        self.assertEqual([0x32AF] * 8, result["scales"].view(torch.int16).flatten().tolist())

    def test_hybrid_assembly_preserves_expected_bf16_tensors(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "assistant"
            output = Path(work) / "gptq"
            for path in (source, output):
                path.mkdir()
            tensors = {"norm.weight": torch.ones(8, dtype=torch.bfloat16)}
            for stem in ("fc", "layers.0.self_attn.o_proj", "layers.0.self_attn.q_proj"):
                tensors[f"{stem}.weight_packed"] = torch.full((8, 128), 0x7F, dtype=torch.uint8)
                tensors[f"{stem}.weight_scale"] = torch.full((8, 1), 0.5, dtype=torch.float16)
                tensors[f"{stem}.weight_offset"] = torch.full((8, 1), -0.5, dtype=torch.float16)
            save_file(tensors, source / "model.safetensors")
            prepare.convert_assistant(torch, safe_open, save_file, source, output, "cpu")
            with safe_open(output / "model.safetensors", framework="pt", device="cpu") as f:
                self.assertEqual({"fc.weight", "norm.weight", "layers.0.self_attn.q_proj.weight",
                                  *(f"layers.0.self_attn.o_proj.{key}" for key in
                                    ("qweight", "scales", "qzeros", "g_idx"))}, set(f.keys()))
                self.assertEqual(torch.bfloat16, f.get_tensor("fc.weight").dtype)
                self.assertEqual([7.25, 3.25], f.get_tensor("fc.weight")[0, :2].tolist())

    def test_target_assembly_omits_tower_and_keeps_projector(self):
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "target"
            output = Path(work) / "gptq"
            for path in (source, output):
                path.mkdir()
            base = "model.language_model.layers.0.self_attn.q_proj"
            packed = {
                f"{base}.weight_packed": torch.full((8, 128), 0x7F, dtype=torch.uint8),
                f"{base}.weight_scale": torch.full((8, 1), 0.5, dtype=torch.float16),
                f"{base}.weight_offset": torch.full((8, 1), -0.5, dtype=torch.float16),
            }
            items = [packed, {"model.vision_tower.layer.weight": torch.ones(8)}, {
                "model.language_model.norm.weight": torch.ones(8)}, {"model.vision_projection.weight": torch.ones(8)}]
            index = {}
            for name, tensors in zip(prepare.SHARD_FILES, items, strict=True):
                save_file(tensors, source / name)
                index.update(dict.fromkeys(tensors, name))
            (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            prepare.convert_target(torch, safe_open, save_file, source, output, "cpu")
            index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual({"model.language_model.norm.weight", "model.vision_projection.weight",
                              *(f"{base}.{key}" for key in ("qweight", "scales", "qzeros", "g_idx"))}, set(index))


if __name__ == "__main__":
    unittest.main()
