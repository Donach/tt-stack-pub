#!/usr/bin/env python3
"""A stand-in for the docker CLI in the tt-prefill VM test (no cards, no images, no network).

It keeps its state in /var/lib/fake-docker and logs every call to calls.log there.
- `pull` / `load` make the pinned image present (layers from PINS).
- `image inspect` prints the pinned layers, or a wrong list if /var/lib/fake-docker/bad-layers exists.
- `run --rm ...` (the card probe) prints "probe ok".
- `run --name N ...` (the server) records its argv, writes a boot log with the banners of
  BANNERS (one banner is left out if /var/lib/fake-docker/drop-banner exists), then serves
  /v1/completions, /v1/models and /metrics on --port until it gets SIGTERM.
- `inspect`, `logs`, `stop`, `rm`, `ps` act on that state.
"""
import http.server
import json
import os
import signal
import sys
from pathlib import Path

STATE = Path("/var/lib/fake-docker")
PINS = os.environ["FAKE_DOCKER_PINS"]
BANNERS = os.environ["FAKE_DOCKER_BANNERS"]


def opt(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def strip_global(argv):
    # `docker --config DIR pull ...`
    while argv and argv[0].startswith("--"):
        argv = argv[2:]
    return argv


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    argv = strip_global(sys.argv[1:])
    with open(STATE / "calls.log", "a") as f:
        f.write(json.dumps(argv) + "\n")
    cmd = argv[0] if argv else ""
    pins = json.load(open(PINS))

    if cmd in ("pull", "load"):
        if cmd == "load":
            sys.stdin.buffer.read()
        (STATE / "image").write_text("present")
        print(f"fake-docker: {cmd} ok")
        return 0

    if cmd == "image" and argv[1] == "inspect":
        if not (STATE / "image").exists():
            print("Error: No such image", file=sys.stderr)
            return 1
        fmt = opt(argv, "-f")
        if "RootFS.Layers" in fmt:
            layers = pins["diff_ids"]
            if (STATE / "bad-layers").exists():
                layers = layers[:-1]
            print(json.dumps(layers, separators=(",", ":")))
        else:
            print(pins["config"])
        return 0

    if cmd == "run":
        if "--rm" in argv:
            print("probe ok")
            return 0
        name = opt(argv, "--name")
        port = int(opt(argv, "--port"))
        model = opt(argv, "--model")
        (STATE / "run-argv.json").write_text(json.dumps(argv))
        spec = json.load(open(BANNERS))
        lines = list(spec["banners"])
        if (STATE / "drop-banner").exists():
            lines = lines[1:]
        for b, n in spec["min_counts"].items():
            lines += [b] * n
        (STATE / f"{name}.log").write_text("\n".join(lines) + "\n")
        (STATE / f"{name}.running").write_text(str(os.getpid()))

        class H(http.server.BaseHTTPRequestHandler):
            def _send(self, body):
                b = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send({"data": [{"id": "qwen3.8-27b-tt", "root": model}]})
                else:
                    self._send({"ok": True})

            def do_POST(self):
                self._send({"choices": [{"text": "pong"}]})

            def log_message(self, *a):
                pass

        def stop(*_):
            (STATE / f"{name}.running").unlink(missing_ok=True)
            os._exit(0)

        signal.signal(signal.SIGTERM, stop)
        http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
        return 0

    if cmd == "inspect":
        name = argv[-1]
        running = (STATE / f"{name}.running").exists()
        known = running or (STATE / f"{name}.log").exists()
        if not known:
            return 1
        fmt = opt(argv, "-f", "")
        if "State.Running" in fmt:
            print("true" if running else "false")
        elif "ExitCode" in fmt:
            print("0")
        elif "Id" in fmt:
            print("fakecontainerid")
        return 0

    if cmd == "logs":
        name = argv[-1]
        p = STATE / f"{name}.log"
        if p.exists():
            sys.stdout.write(p.read_text())
        return 0

    if cmd == "stop":
        name = argv[-1]
        p = STATE / f"{name}.running"
        if p.exists():
            try:
                os.kill(int(p.read_text()), signal.SIGTERM)
            except ProcessLookupError:
                pass
            p.unlink(missing_ok=True)
        return 0

    if cmd == "rm":
        (STATE / f"{argv[-1]}.log").unlink(missing_ok=True)
        return 0

    if cmd == "ps":
        return 0

    print(f"fake-docker: unsupported {argv}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
