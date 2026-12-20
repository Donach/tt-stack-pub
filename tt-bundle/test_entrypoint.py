#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests of tt-bundle/entrypoint.py: argv rewriting, env from the bundle options, RAM check, weights
checks, exit codes. Stdlib only.

    SERVING_JSON=<serving.json from mkbundle.py serving> python3 -m unittest test_entrypoint.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
EP_PATH = Path(os.environ.get("ENTRYPOINT", HERE / "entrypoint.py"))
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("entrypoint", EP_PATH)
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)
SERVING = json.loads(Path(os.environ["SERVING_JSON"]).read_text())
W = SERVING["weights"]

# What tt-model's vllm-plugin launcher renders from the manifest (launchers.VllmPluginLauncher.serve_argv).
LAUNCH = ["vllm", "serve", W["repo"], "--revision", W["revision"], "--max-model-len", "262144",
          "--max-num-seqs", "8", "--block-size", "2048", "--additional-config",
          json.dumps({"tt": {"fabric_config": "FABRIC_1D", "l1_small_size": 24576,
                             "sample_on_device_mode": "decode_only", "trace_region_size": 1342177280}}),
          "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--reasoning_parser", "qwen3"]


def kv(argv, flag):
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.hf = self.root / "hf"
        self.snap = self.snapshot(W["repo"], W["revision"],
                                  {"model.x": "model-1.safetensors", "mtp.fc.weight": "model-4.safetensors"},
                                  ["config.json"])
        self.proc = self.root / "proc-root"
        (self.proc / "proc").mkdir(parents=True)
        (self.proc / "sys/fs/cgroup").mkdir(parents=True)
        self.mem(128)
        self.env = {"HF_HOME": str(self.hf), "TT_CACHE_PATH": "/tensor-cache", "TT_METAL_CACHE": "/cache",
                    "MESH_DEVICE": "P300", "HF_MODEL": W["repo"],
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin")}

    def tearDown(self):
        self.td.cleanup()

    def snapshot(self, repo, rev, wmap, extra, only=None):
        snap = self.hf / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        snap.mkdir(parents=True)
        (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}))
        for n in (only if only is not None else set(wmap.values())):
            (snap / n).write_text("")
        for n in extra:
            (snap / n).write_text("{}")
        return snap

    def mem(self, avail_gib, limit_gib=None, usage_gib=0):
        (self.proc / "proc/meminfo").write_text(f"MemTotal: 1 kB\nMemAvailable: {avail_gib << 20} kB\n")
        (self.proc / "sys/fs/cgroup/memory.max").write_text("max" if limit_gib is None else str(limit_gib << 30))
        (self.proc / "sys/fs/cgroup/memory.current").write_text(str(usage_gib << 30))

    def run_ep(self, extra=(), port="8000", env=None):
        argv = LAUNCH + SERVING_ARGS_FROM_MANIFEST + ["--port", port] + list(extra)
        return ep.translate(argv, dict(env or self.env), SERVING, str(self.proc))


def _manifest_args():
    """serve.args as tt-model renders them: the production args minus the first-class fields above."""
    first = {"--max-num-seqs", "--max-model-len", "--block-size", "--reasoning-parser", "--enable-auto-tool-choice",
             "--tool-call-parser", "--additional-config"}
    return ep.flatten([(k, v) for k, v in ep.split_items(SERVING["args"]) if ep.norm_flag(k) not in first])


SERVING_ARGS_FROM_MANIFEST = _manifest_args()


class TestArgv(Fixture):
    def test_production_command(self):
        new, env, banners = self.run_ep()
        self.assertEqual(new[:3], ep.API_SERVER)
        self.assertEqual(kv(new, "--model"), [str(self.snap)])
        i = new.index("--served-model-name")
        self.assertEqual(new[i + 1:i + 3], [SERVING["served_model_name"], W["repo"]])
        body = new[i + 3:-4]
        self.assertEqual(body, SERVING["args"], "production args, in production order, nothing added")
        self.assertEqual(new[-4:], ["--host", "0.0.0.0", "--port", "8000"])
        self.assertNotIn("--revision", new)
        self.assertIn("TT_BUNDLE_ARGS production", banners)

    def test_override_is_kept_and_reported(self):
        new, _, banners = self.run_ep(["--max-num-seqs", "4", "--enforce-eager"])
        self.assertEqual(new[-7:-4], ["--max-num-seqs", "4", "--enforce-eager"])
        self.assertEqual(kv(new, "--max-num-seqs"), ["4"])
        self.assertIn("--max_num_seqs", new)  # production value stays; the later flag wins in vLLM
        self.assertTrue(any(b.startswith("TT_BUNDLE_ARGS overrides=") and "--enforce-eager" in b for b in banners))

    def test_equal_json_with_other_spacing_is_not_an_override(self):
        _, _, banners = self.run_ep(["--override-generation-config",
                                     '{"top_p": 0.95, "top_k": 20, "temperature": 1.0, "min_p": 0.0}'])
        self.assertIn("TT_BUNDLE_ARGS production", banners)

    def test_port_from_launch(self):
        new, _, _ = self.run_ep(port="20003")
        self.assertEqual(new[-2:], ["--port", "20003"])

    def test_refused_flags(self):
        for flag in ("--model", "--served-model-name"):
            with self.assertRaises(ep.BundleError):
                self.run_ep([flag, "x"])

    def test_wrong_repo_refused(self):
        argv = ["vllm", "serve", "other/repo", "--port", "1"]
        with self.assertRaises(ep.BundleError):
            ep.translate(argv, self.env, SERVING, str(self.proc))

    def test_missing_port_refused(self):
        with self.assertRaises(ep.BundleError):
            ep.translate(LAUNCH, self.env, SERVING, str(self.proc))


class TestEnv(Fixture):
    def test_production_env_filled(self):
        _, env, _ = self.run_ep()
        tensor = f"/tensor-cache/{W['revision'][:12]}-p300"
        self.assertEqual(env["HF_MODEL"], str(self.snap))
        self.assertEqual(env["HOME"], tensor)
        self.assertEqual(env["TT_CACHE_PATH"], tensor)
        self.assertEqual(env["TT_METAL_CACHE"], "/cache/" + SERVING["metal_cache_key"])
        self.assertEqual(env["QWEN36_MTP_BATCH_WEIGHTS"], str(self.snap))
        self.assertEqual(env["QWEN36_KV_HOST_TIER_GIB"], "52")
        self.assertEqual(env["QWEN36_PREFIX_MAX_SNAPSHOTS"], "auto")
        self.assertEqual(env["QWEN36_PD_EXPORT"], "1")
        self.assertNotIn("QWEN36_PD_EXPORT_TARGET_ALLOW", env)
        self.assertEqual(env["USER"], "tt")
        for k, v in env.items():
            self.assertNotRegex(v, r"@[A-Z_]+@", k)
            self.assertNotIn("${", v, k)

    def test_pd_decode_forms(self):
        cases = [
            (["--pd-decode=decode.example"], "decode.example:18731"),
            (["--pd-decode", "decode.example:19000"], "decode.example:19000"),
            (["--pd-decode=a:1,b", "--pd-decode=c:3", "--pd-decode=a:1"], "a:1,b:18731,c:3"),
            (["--pd-decode=[fd00::2]"], "[fd00::2]:18731"),
            (["--pd-decode=[fd00::2]:5"], "[fd00::2]:5"),
        ]
        for extra, want in cases:
            new, env, banners = self.run_ep(extra)
            self.assertEqual(env["QWEN36_PD_EXPORT_TARGET_ALLOW"], want, extra)
            self.assertFalse(any("pd-decode" in a for a in new), new)
            self.assertIn(f"TT_BUNDLE_PD_DECODE allow={want}", banners)

    def test_pd_decode_bad(self):
        for bad in ("fd00::2", "host:0", "host:x", "*:18731", "[fd00::2", ":18731"):
            with self.assertRaises(ep.BundleError, msg=bad):
                self.run_ep([f"--pd-decode={bad}"])

    def test_revision_from_launch(self):
        argv = ["vllm", "serve", W["repo"], "--revision", "b" * 40, "--port", "1"]
        with self.assertRaises(ep.BundleError):  # tt-model asked for a revision the cache does not hold
            ep.translate(argv, self.env, SERVING, str(self.proc))


class TestMemory(Fixture):
    def tier(self, banners):
        return [b for b in banners if b.startswith("TT_BUNDLE_HOST_KV")][0]

    def kv_gib(self, new):
        return json.loads(kv(new, "--kv-transfer-config")[0])["kv_connector_extra_config"]["host_gib"]

    def test_production_when_76_gib_free(self):
        self.mem(76)
        new, env, b = self.run_ep()
        self.assertEqual((env["QWEN36_KV_HOST_TIER_GIB"], self.kv_gib(new)), ("52", 52))
        self.assertIn("production ", self.tier(b))

    def test_auto_shrinks(self):
        self.mem(64)
        new, env, b = self.run_ep()
        self.assertEqual((env["QWEN36_KV_HOST_TIER_GIB"], self.kv_gib(new)), ("40", 40))
        self.assertIn("BELOW_PRODUCTION", self.tier(b))

    def test_cgroup_limit_counts(self):
        self.mem(500, limit_gib=50, usage_gib=2)
        _, env, _ = self.run_ep()
        self.assertEqual(env["QWEN36_KV_HOST_TIER_GIB"], "24")

    def test_refuses_below_minimum(self):
        self.mem(31)
        with self.assertRaises(ep.MemoryRefused):
            self.run_ep()
        self.mem(32)
        _, env, _ = self.run_ep()
        self.assertEqual(env["QWEN36_KV_HOST_TIER_GIB"], "8")

    def test_explicit(self):
        self.mem(20)
        new, env, b = self.run_ep(["--host-kv-gib=12"])
        self.assertEqual((env["QWEN36_KV_HOST_TIER_GIB"], self.kv_gib(new)), ("12", 12))
        for bad in ("0", "53", "x", "1.5"):
            with self.assertRaises(ep.BundleError):
                self.run_ep([f"--host-kv-gib={bad}"])

    def test_no_meminfo_means_production(self):
        os.remove(self.proc / "proc/meminfo")
        _, env, _ = self.run_ep()
        self.assertEqual(env["QWEN36_KV_HOST_TIER_GIB"], "52")


class TestWeights(Fixture):
    def test_missing_snapshot_names_the_fix(self):
        os.remove(self.snap / "config.json")
        with self.assertRaises(ep.BundleError) as cm:
            self.run_ep()
        self.assertIn("hf auth login", str(cm.exception))

    def test_missing_shard(self):
        os.remove(self.snap / "model-1.safetensors")
        with self.assertRaises(ep.BundleError):
            self.run_ep()

    def test_missing_mtp_shard(self):
        os.remove(self.snap / "model-4.safetensors")
        with self.assertRaises(ep.BundleError):
            self.run_ep()

    def test_index_without_mtp(self):
        (self.snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-1.safetensors"}}))
        with self.assertRaises(ep.BundleError) as cm:
            self.run_ep()
        self.assertIn("MTP", str(cm.exception))


class TestMain(Fixture):
    """The script as the container runs it: exit codes and the dry-run JSON."""

    def main(self, argv, **env):
        bdir = self.root / "bundle"
        bdir.mkdir(exist_ok=True)
        (bdir / "serving.json").write_text(json.dumps(SERVING))
        e = dict(self.env, TT_BUNDLE_DIR=str(bdir), TT_BUNDLE_PROC_ROOT=str(self.proc), PYTHONDONTWRITEBYTECODE="1",
                 **env)
        return subprocess.run([sys.executable, str(EP_PATH)] + argv, env=e, capture_output=True, text=True)

    def test_dry_run(self):
        r = self.main(LAUNCH + SERVING_ARGS_FROM_MANIFEST + ["--port", "8000", "--pd-decode=d:1"],
                      TT_BUNDLE_DRY_RUN="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout[r.stdout.index("{"):])
        self.assertEqual(out["argv"][:3], ep.API_SERVER)
        self.assertEqual(out["env"]["QWEN36_PD_EXPORT_TARGET_ALLOW"], "d:1")
        self.assertIn("TT_BUNDLE engaged", r.stdout)

    def test_exit_codes(self):
        self.assertEqual(self.main(LAUNCH).returncode, 97)  # no --port
        self.mem(10)
        self.assertEqual(self.main(LAUNCH + ["--port", "1"], TT_BUNDLE_DRY_RUN="1").returncode, 98)

    def test_other_commands_pass_through(self):
        r = self.main(["sh", "-c", "echo through"])
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "through"))

    def test_help(self):
        r = self.main(["--help"])
        self.assertEqual(r.returncode, 0)
        self.assertIn("--pd-decode", r.stdout)


if __name__ == "__main__":
    unittest.main()
