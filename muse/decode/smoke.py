#!/usr/bin/env python3
"""Check routed image and streamed MP4 inference with generated fixtures."""

import argparse
import base64
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen
import uuid
import zlib


def png():
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    size = 192
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    row = b"\x00" + b"\xff\x00\x00" * size
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b"")


def mp4():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fixture.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=192x192:r=12:d=2",
             "-f", "lavfi", "-i", "color=blue:s=192x192:r=12:d=2", "-filter_complex",
             "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True,
        )
        return path.read_bytes()


def smoke(args, modality, mime, media, expected, prompt, *, stream):
    part = f"{modality}_url"
    request = {
        "model": args.model, "temperature": 0, "max_tokens": 512, "stream": stream,
        "messages": [{"role": "user", "content": [
            {"type": part, part: {"url": f"data:{mime};base64,{base64.b64encode(media).decode()}"}},
            {"type": "text", "text": prompt},
        ]}],
        "cache_salt": f"muse-smoke-{uuid.uuid4().hex}",
        "reasoning_effort": "low",
    }
    started = time.monotonic()
    answer = []
    first_content = None
    done = False
    with urlopen(Request(args.url, json.dumps(request).encode(), {"Content-Type": "application/json"}),
                 timeout=args.timeout) as response:
        if response.headers.get("X-PD-Vision-Prefix") != "imported":
            raise ValueError(f"{modality} did not confirm a fresh TT import")
        if stream:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                event = json.loads(payload)
                if event.get("error"):
                    raise ValueError("the video stream returned an error")
                for choice in event.get("choices", []):
                    if content := choice.get("delta", {}).get("content"):
                        if first_content is None:
                            first_content = time.monotonic() - started
                        answer.append(content)
        else:
            choice = json.load(response)["choices"][0]
            answer.append(choice["message"]["content"] or "")
            done = bool(choice["finish_reason"])
    visible = "".join(answer)
    if not done or re.findall(r"\b(red|blue)\b", visible.lower()) != expected:
        raise ValueError(f"{modality} failed the semantic or completion gate: {visible!r}")
    print(json.dumps({"modality": modality, "answer": visible, "imported": True,
                      "first_content_s": first_content, "elapsed_s": time.monotonic() - started}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766/v1/chat/completions")
    parser.add_argument("--model", default="muse-glimmer-1.5-rtx")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    smoke(args, "image", "image/png", png(), ["red"], "What color is the image? Answer with the color only.", stream=False)
    smoke(args, "video", "video/mp4", mp4(), ["red", "blue"],
          "What are the first and last colors? Answer with only the two colors in order.", stream=True)


if __name__ == "__main__":
    main()
