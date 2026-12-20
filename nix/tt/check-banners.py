#!/usr/bin/env python3
"""Check the boot log of the TT serving container against expected-banners.json.

Usage: docker logs NAME 2>&1 | check-banners.py expected-banners.json

The serving code prints one "engaged" line for each optimisation that it turned on.
An endpoint that answers is not proof that the server runs the measured configuration,
so the unit refuses a server when:
  - a line from "banners" is missing,
  - a line from "absent" is present,
  - a line from "min_counts" occurs fewer times than its count.
Exit 0 when all checks pass, 1 otherwise.
"""
import json
import sys


def main():
    spec = json.load(open(sys.argv[1]))
    logs = sys.stdin.read()
    bad = []
    bad += [f"missing banner: {b!r}" for b in spec["banners"] if b not in logs]
    bad += [f"unexpected banner: {b!r}" for b in spec["absent"] if b in logs]
    for b, n in spec["min_counts"].items():
        c = logs.count(b)
        if c < n:
            bad.append(f"{b!r} x{c} < {n}")
    if bad:
        for line in bad:
            print(f"tt-prefill-readiness: {line}", file=sys.stderr)
        print(f"tt-prefill-readiness: REFUSING the server: {len(bad)} banner check(s) failed", file=sys.stderr)
        return 1
    print(f"tt-prefill-readiness: banners verified ({len(spec['banners'])} required, "
          f"{len(spec['absent'])} forbidden, {len(spec['min_counts'])} counted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
