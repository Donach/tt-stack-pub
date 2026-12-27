"""Cardless release checks for the Muse decode launch contract."""

import argparse
from pathlib import Path
import tempfile
import unittest

from launch import PROFILE, prepare, private_shm


class LaunchTests(unittest.TestCase):
    def args(self):
        return argparse.Namespace(
            models=Path("/models"), state=Path("/state"), shm_dir=Path("/dev/shm/muse-test"),
            listen="127.0.0.1", tt_host="prefill.example", print=True,
        )

    def test_decode_uses_matched_k5_and_host_kv(self):
        argv, env, required = prepare("decode", self.args())
        option = lambda name: argv[argv.index(name) + 1]
        self.assertEqual(option("--host"), "127.0.0.1")
        self.assertEqual(option("--tensor-parallel-size"), "4")
        self.assertEqual(option("--kv-cache-dtype"), "fp8")
        self.assertEqual(PROFILE["graph"]["max_cudagraph_capture_size"], 48)
        self.assertIn('"num_speculative_tokens": 5', option("--speculative-config"))
        self.assertIn('"cpu_bytes_to_use": 51539607552', option("--kv-transfer-config"))
        self.assertEqual(env["RTXOPT_FI_PLAN_RING"], "16")
        self.assertTrue(all(path.name == "config.json" for path in required))

    def test_vision_uses_cpu_and_a_separate_renderer(self):
        rtx, rtx_env, _ = prepare("decode", self.args())
        argv, env, _ = prepare("router", self.args())
        self.assertIn("http://127.0.0.1:18767", argv)
        self.assertIn("http://127.0.0.1:8765", argv)
        self.assertIn("prefill.example", argv)
        self.assertEqual(argv[argv.index("--vision-tt-port") + 1], "18003")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["MUSE_PD_VISION_CPU_ATTENTION"], "1")
        self.assertEqual(env["MUSE_PD_SHM_DIR"], rtx_env["MUSE_PD_SHM_DIR"])
        renderer, renderer_env, _ = prepare("renderer", self.args())
        self.assertIn("launch_renderer.py", Path(renderer[1]).name)
        self.assertEqual(renderer_env["CUDA_VISIBLE_DEVICES"], "")

    def test_reject_unsafe_shared_memory_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            for path in (Path(temp_dir), Path("/dev/shm"), Path("/dev/shm/nested/unsafe")):
                with self.assertRaises(ValueError):
                    private_shm(path)


if __name__ == "__main__":
    unittest.main()
