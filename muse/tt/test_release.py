#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cardless checks for the Muse OCI layer and launch contract."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, call, patch


SOURCE, IMAGE = map(Path, sys.argv[1:3])
del sys.argv[1:3]
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("entrypoint", SOURCE / "entrypoint.py")
entrypoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entrypoint)
RELEASE = json.loads((SOURCE / "release.json").read_text())


class TestLaunch(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env = {"HF_HOME": str(self.home), "TT_CACHE_PATH": str(self.home / "cache")}
        self.snapshots = {}
        for role, pin in RELEASE["weights"].items():
            folder = self.home / "hub" / ("models--" + pin["repo"].replace("/", "--")) / "snapshots" / pin["revision"]
            folder.mkdir(parents=True)
            self.snapshots[role] = folder
            for name in pin["required"]:
                (folder / name).write_text("{}")
            if role in ("target", "assistant"):
                (folder / "test.safetensors").touch()
                (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "test.safetensors"}}))

    def test_exact_context_and_offline_assets(self):
        cmd, env = entrypoint.launch(["--host", "192.0.2.1", "--pd-tcp-port", "8000",
                                      "--pd-media-tcp-port", "18002"], self.env, RELEASE)
        self.assertIn("muse_tp2.server", cmd)
        self.assertEqual(cmd[-10:], ["--max-seq-len", "262144", "--host", "192.0.2.1", "--port", "8001",
                                    "--pd-tcp-port", "8000", "--pd-media-tcp-port", "18002"])
        self.assertIn(str(self.snapshots["target"]), cmd)
        self.assertEqual(env["MUSE_TP2_ASSISTANT_PATH"], str(self.snapshots["assistant"]))
        self.assertEqual(env["MUSE_TP2_LIGHTNING_INDEXER_PATH"],
                         str(self.snapshots["indexer"] / "lightning_indexer_bf16.safetensors"))
        self.assertEqual(env["MUSE_TP2_DFLASH_CTX"], "1")
        self.assertEqual(env["MUSE_TP2_SWA_EXACT_MODE"], "chunked_sdpa")
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_defaults_keep_listeners_off(self):
        cmd, _ = entrypoint.launch([], self.env, RELEASE)
        self.assertEqual(cmd[-8:], ["--host", "127.0.0.1", "--port", "8001",
                                   "--pd-tcp-port", "0", "--pd-media-tcp-port", "0"])

    def test_prepared_flat_weights(self):
        import shutil

        root = self.home / "flat"
        for role in ("target", "assistant"):
            leaf = RELEASE["weights"][role]["repo"].split("/", 1)[1]
            shutil.copytree(self.snapshots[role], root / leaf)
        shutil.copyfile(self.snapshots["indexer"] / "lightning_indexer_bf16.safetensors",
                        root / "lightning_indexer_bf16.safetensors")
        cmd, env = entrypoint.launch(["--prepared-weights", str(root)], self.env, RELEASE)
        self.assertIn(str(root / "Muse-Glimmer-1.5-30B-INT4"), cmd)
        self.assertEqual(env["MUSE_TP2_LIGHTNING_INDEXER_PATH"], str(root / "lightning_indexer_bf16.safetensors"))

    def test_bad_ports_fail(self):
        for args in (["--pd-media-tcp-port", "18002"],
                     ["--pd-media-tcp-port", "8000", "--pd-tcp-port", "8000"],
                     ["--port", "0"], ["--port", "65536"], ["--cli-http-only", "--pd-tcp-port", "8000"],
                     ["--cli-http-only", "--prepared-weights", "/weights"]):
            with self.subTest(args=args), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                entrypoint.launch(args, self.env, RELEASE)

    def test_missing_shard_fails_before_exec(self):
        (self.snapshots["target"] / "test.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete or invalid"):
            entrypoint.launch([], self.env, RELEASE)


class TestTransport(unittest.TestCase):
    def test_server_forces_media_to_loopback_on_host_network(self):
        sys.path.insert(0, str(SOURCE / "src"))
        self.addCleanup(sys.path.remove, str(SOURCE / "src"))
        from muse_tp2 import server

        engine = Mock()
        uvicorn = Mock()
        with (patch.dict(sys.modules, {"uvicorn": uvicorn}),
              patch.object(server, "TP2ServingEngine", return_value=engine),
              patch.object(server, "build_app", return_value="app"),
              patch.object(server, "start_pd_tcp_server") as listen,
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(server.main(["--model-path", "/weights/target", "--host", "192.0.2.1",
                                          "--port", "8001", "--pd-tcp-port", "8000",
                                          "--pd-media-tcp-port", "18002"]), 0)
        self.assertEqual(listen.call_args_list, [
            call(engine, "192.0.2.1", 8000),
            call(engine, "127.0.0.1", 18002, media_enabled=True),
        ])
        uvicorn.run.assert_called_once_with("app", host="192.0.2.1", port=8001)


class TestImage(unittest.TestCase):
    def test_content_addressed_image_and_curated_layer(self):
        blobs = IMAGE / "blobs/sha256"

        def blob(desc):
            algorithm, digest = desc["digest"].split(":", 1)
            self.assertEqual(algorithm, "sha256")
            data = (blobs / digest).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            self.assertEqual(len(data), desc["size"])
            return data

        index = json.loads((IMAGE / "index.json").read_bytes())
        manifest = json.loads(blob(index["manifests"][0]))
        config = json.loads(blob(manifest["config"]))
        self.assertEqual(config["config"]["Entrypoint"], ["/opt/venv/bin/python3", "/opt/muse/entrypoint.py"])
        self.assertEqual(config["rootfs"]["diff_ids"], [layer["digest"] for layer in manifest["layers"]])
        self.assertEqual(len(manifest["layers"]), 4)
        self.assertEqual(manifest["layers"][1], manifest["layers"][2])
        blob(manifest["layers"][1])
        legacy = json.loads((IMAGE / "manifest.json").read_text())[0]
        self.assertEqual(legacy["Layers"][1], legacy["Layers"][2])
        last = blob(manifest["layers"][-1])
        with tarfile.open(fileobj=io.BytesIO(last)) as layer:
            members = {member.name: layer.extractfile(member).read() for member in layer if member.isfile()}
        paths = {f"opt/muse/{path.relative_to(SOURCE)}": path.read_bytes()
                 for path in (list((SOURCE / "src/muse_tp2").glob("*.py"))
                              + [SOURCE / "entrypoint.py", SOURCE / "release.json"])}
        self.assertEqual(members, paths)
        self.assertEqual(len(paths), 15)
        for name, data in members.items():
            if name.endswith(".py"):
                compile(data, name, "exec")


if __name__ == "__main__":
    unittest.main()
