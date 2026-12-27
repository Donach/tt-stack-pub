#!/usr/bin/env python3
"""Boot the pinned tokenizer/renderer without allocating accelerator memory."""

import argparse
import json
from pathlib import Path
import runpy
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18767)
    parser.add_argument("--model", default="muse-glimmer-1.5-rtx")
    args = parser.parse_args()
    weights = args.weights.resolve()

    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    vllm.platforms.current_platform = CpuPlatform()
    with tempfile.TemporaryDirectory(prefix="muse-render-model-") as directory:
        model = Path(directory)
        raw = json.loads((weights / "config.json").read_text())
        raw.pop("quantization_config", None)
        (model / "config.json").write_text(json.dumps(raw))
        for filename in ("chat_template.jinja", "processor_config.json", "tokenizer_config.json", "tokenizer.json"):
            source = weights / filename
            if not source.is_file():
                raise FileNotFoundError(source)
            (model / filename).symlink_to(source)
        from native_video import register_native_video_loader

        processor = json.loads((weights / "processor_config.json").read_text())
        media_io = register_native_video_loader(processor["video_processor"])
        sys.argv = [
            "render", "--model", str(model), "--host", "127.0.0.1", "--port", str(args.port),
            "--served-model-name", args.model, "--max-model-len", "262144",
            "--chat-template-content-format", "openai", "--reasoning-parser", "muse_glimmer",
            "--tool-call-parser", "muse_glimmer", "--enable-auto-tool-choice",
            "--limit-mm-per-prompt", '{"image":4,"video":2}',
            "--media-io-kwargs", json.dumps(media_io),
        ]
        runpy.run_module("vllm.entrypoints.launchers.render.entry", run_name="__main__")


if __name__ == "__main__":
    main()
