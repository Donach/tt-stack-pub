#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create and validate the native HTTP-only tt-model bundle from the Muse OCI layout."""

import argparse
import json
from pathlib import Path
import shutil
import sys

from tt_kernel import __version__ as TT_MODEL_VERSION
from tt_kernel.build import _sha256_tree, render_model_card
from tt_kernel.container import compose_run, published_ports
from tt_kernel.container_cli import is_package_dir
from tt_kernel.container_manifest import ContainerManifest
from tt_kernel.launchers import launcher_for
from tt_kernel.manifest import Manifest


def build(args):
    sys.path.insert(0, str(args.oci_helpers))
    from mkbundle import read_layout

    release = json.loads((args.source / "release.json").read_text())
    weights = release["weights"]
    metal = json.loads(args.base_lock.read_text())["fork"]
    _, config, digest = read_layout(str(args.image))
    tag = f"tt-model/{release['name']}:{digest[7:19]}"
    pins = {role: {k: spec[k] for k in ("repo", "revision")} for role, spec in weights.items()}
    indexer_pin = {**pins["indexer"], "allow_patterns": weights["indexer"]["required"]}
    card = {
        "base_model": [weights["target"]["repo"]],
        "description": "Muse Glimmer 1.5 30B INT4 on two linked Blackhole P150 cards. The server uses the Muse TP2 runtime on the reproducibly built Tenstorrent image.",
        "intended_use": "Standalone greedy text testing with tt serve. For split prefill and decode, use the separate host-network deployment.",
        "quickstart": "On two cabled P150 cards, run `tt serve donach/muse-glimmer-1.5-30b-tt --profile p150x2` after publication. The launcher downloads the pinned target, assistant and indexer to the Hugging Face cache.",
        "performance": "No throughput or latency measurements are claimed for this bundle.",
        "limitations": "The native launch publishes only the HTTP port. The production split requires direct text KV transport and an authenticated forward to the separate loopback media listener. The standalone server supports greedy text only. Hardware validation of this packaged launch is pending.",
        "licensing": "The image and bundle contain no model weights. Target, assistant and indexer remain on their respective Hub repositories under their own license and use terms. The external Lightning Indexer is MITNC-1.0; check its terms for your use.",
        "license": {"id": "other", "name": "Apache-2.0 bundle; model weights under their own terms",
                    "link": "https://huggingface.co/" + weights["indexer"]["repo"]},
        "pipeline_tag": "text-generation",
    }
    manifest = ContainerManifest.model_validate({
        "schema": "5.1",
        "repo": "donach/" + release["name"],
        "name": release["name"],
        "weights": pins["target"],
        "auxiliary_weights": [pins["assistant"], indexer_pin],
        "kind": "http-server",
        "arch": "blackhole",
        "source": {"tt_metal": {"repo": metal["repo"], "ref": metal["commit"], "sha": metal["commit"]},
                   "code": ["tt_metal"], "ubuntu": "22.04", "python": "3.10"},
        "image": {"registry": "hf"},
        "runtime": {"command": ["--cli-http-only", "--host", "{host}", "--port", "{port}"],
                    "ready_line": "Uvicorn running on"},
        "serve": {"hardware": release["profile"], "mesh_device": "(1, 2)", "port": 8001,
                  "max_model_len": release["context"]},
        "serve_profiles": [{"name": release["profile"], "description": "Two cabled P150 cards, HTTP-only native launch."}],
        "default_profile": release["profile"],
        "card": card,
    })
    manifest.validate_semantics()

    code = args.out / "code/opt/muse"
    shutil.copytree(args.source, code)
    provenance = {
        "image": tag,
        "image_digest": digest,
        "repo": manifest.repo,
        "tt_model_version": TT_MODEL_VERSION,
        "created_at": config["created"],
        "tt_metal": {"sha": metal["commit"], "remote": metal["repo"], "mode": "prebuilt",
                     "pushed": True, "dirty": False},
        "code_sha256": _sha256_tree(args.out / "code"),
        "base_image": {"id": config["config"]["Labels"]["io.tt-stack-pub.base-image"]},
        "builder": "Nix Muse TT runtime OCI and tt-model bundle",
    }
    wire = manifest.to_wire(image_tag=tag, digest=digest, tt_metal_version=metal["commit"],
                            tt_kernel_version=TT_MODEL_VERSION, built=provenance, code_dir="code",
                            hostname="tt-stack-pub-nix", created_at=config["created"])
    (args.out / "README.md").write_text(render_model_card(manifest, provenance))
    (args.out / "tt_kernel_manifest.json").write_text(wire.to_json())
    shutil.copyfile(args.license, args.out / "LICENSE")
    image = args.out / "image"
    image.mkdir()
    for name in ("blobs", "manifest.json", "oci-layout"):
        (image / name).symlink_to(args.image / name)
    # tt-model's skopeo import resolves the OCI ref named "latest".
    index = json.loads((args.image / "index.json").read_text())
    index["manifests"][0]["annotations"]["org.opencontainers.image.ref.name"] = "latest"
    (image / "index.json").write_text(json.dumps(index, separators=(",", ":")) + "\n")
    (args.out / "provenance").mkdir()
    (args.out / "provenance/tt-base.json").write_text(json.dumps({
        "image": provenance["base_image"]["id"], "tt_metal": {"repo": metal["repo"], "commit": metal["commit"]},
    }, indent=2) + "\n")


def validate(args):
    assert is_package_dir(args.bundle)
    image = args.bundle / "image"
    index = json.loads((image / "index.json").read_text())
    desc, = index["manifests"]
    assert desc["annotations"]["org.opencontainers.image.ref.name"] == "latest"
    algorithm, digest = desc["digest"].split(":", 1)
    assert (image / "blobs" / algorithm / digest).is_file()
    raw = (args.bundle / "tt_kernel_manifest.json").read_text()
    wire = Manifest.from_json(raw)
    profile = wire.container.resolve_profile("p150x2")
    assert wire.container.default_profile == "p150x2"
    assert profile.max_model_len == 262144
    assert len(wire.auxiliary_weights) == 2
    assert wire.container.built["code_sha256"] == _sha256_tree(args.bundle / "code")
    launcher = launcher_for(wire.container.kind)
    assert published_ports(wire, profile) == [8001]
    command = launcher.serve_argv(wire, profile)
    assert command == ["--cli-http-only", "--host", "0.0.0.0", "--port", "8001"]
    docker = compose_run(wire, profile, command, launcher.serve_env(wire, profile),
                         hf_home_dir=Path("/fixture/hf"), include_hf_token=False, device_ids=[0, 1])
    assert [docker[i + 1] for i, arg in enumerate(docker) if arg == "--publish"] == ["8001:8001"]
    assert docker[-len(command):] == command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    package = commands.add_parser("build")
    for option in ("source", "image", "base-lock", "oci-helpers", "license", "out"):
        package.add_argument("--" + option, type=Path, required=True)
    check = commands.add_parser("check")
    check.add_argument("bundle", type=Path)
    args = parser.parse_args()
    (build if args.command == "build" else validate)(args)


if __name__ == "__main__":
    main()
