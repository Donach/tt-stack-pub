{
  pkgs,
  lib ? pkgs.lib,
  src,
}:

# The public benchmark suite (see docs/benchmarking.md). flake.nix merges this set into packages.x86_64-linux.
#
#   bench-pool          the public token pool (8 docs, traffic-tokpool-v1), built from vLLM sources + the tokenizer
#   bench-tokenizer     the Qwen3.8-27B tokenizer.json (fetched from Hugging Face by hash)
#   bench-mixed         the mixed-load window (agentic sessions + interactive chats) against any OpenAI-compatible URL
#   bench-mock          a dry run: mock server + a 90 s mixed-load window against it
#   bench-table         markdown table from summary JSONs
#   bench-sanitize      strip URLs, hosts and addresses from a summary before you share it
#   bench-localmaxxing  fetch, verify (sha256) and run llm-inference-bench v0.7.7 with our matrix
let
  benchSrc = builtins.path {
    path = src + "/bench";
    name = "tt-stack-pub-bench";
    filter = p: _t: baseNameOf p != "__pycache__" && !(lib.hasSuffix ".pyc" p);
  };

  python = pkgs.python3.withPackages (ps: [
    ps.aiohttp
    ps.tokenizers
    ps.jsonschema
  ]);

  # tokenizer.json of the Qwen3.8-27B checkpoint family (same file as the published W4A16 checkpoint).
  tokenizer = pkgs.fetchurl {
    name = "qwen3.8-27b-tokenizer.json";
    url = "https://huggingface.co/wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16/resolve/cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4/tokenizer.json";
    hash = "sha256-BrlQk1LSr1A4GrIkfgg7gNMtXAq6kcJyyp/3Kbag5SM=";
  };

  # vLLM source (Apache-2.0) at a pinned commit: the text of the public pool.
  vllmRev = "5df63a7203cdb9328d824a27b682e77c7b9928be";
  vllmSrc = pkgs.fetchFromGitHub {
    owner = "vllm-project";
    repo = "vllm";
    rev = vllmRev;
    hash = "sha256-0PCIVC0PuW4uiKRoy159HmwIBg26Chq65XFiWyZ0CMM=";
  };

  # The published sha256 of pool.jsonl.xz. The build fails if the output differs.
  poolSha256 = "938bb7fdebf62aff74332e7e1d8e1cd23e98ba405f53735a2472401e147ee685";

  mkPool =
    {
      name,
      docTokens ? "agent-v1",
      expectSha ? null,
    }:
    pkgs.runCommand name
      {
        nativeBuildInputs = [ python ];
        passthru = { inherit tokenizer vllmSrc vllmRev; };
        meta.description = "Public token pool for the mixed-load benchmark (vLLM ${builtins.substring 0 12 vllmRev} sources, Qwen3.8-27B tokenizer)";
      }
      ''
        mkdir -p $out
        python3 ${benchSrc}/pool/build_pool.py --src ${vllmSrc} --src-rev ${vllmRev} \
          --tokenizer ${tokenizer} --doc-tokens ${docTokens} --out $out/pool.jsonl.xz > $out/build.json
        cat $out/build.json
        sha256sum $out/pool.jsonl.xz | cut -d' ' -f1 > $out/pool.jsonl.xz.sha256
        ${lib.optionalString (expectSha != null) ''
          got=$(cat $out/pool.jsonl.xz.sha256)
          if [ "$got" != "${expectSha}" ]; then
            echo "pool sha256 $got differs from the published ${expectSha}" >&2
            exit 1
          fi
        ''}
      '';

  bench-pool = mkPool {
    name = "bench-pool";
    expectSha = poolSha256;
  };

  # Everything a run needs, in one directory: scripts, traces, schema, pool, tokenizer.
  bench-share = pkgs.runCommand "bench-share" { } ''
    mkdir -p $out
    cp -r ${benchSrc}/. $out/
    chmod -R u+w $out
    ln -s ${bench-pool}/pool.jsonl.xz $out/pool.jsonl.xz
    ln -s ${tokenizer} $out/tokenizer.json
  '';

  bench-mixed = pkgs.writeShellApplication {
    name = "bench-mixed";
    runtimeInputs = [ python ];
    text = ''
      # Mixed-load window with the published defaults. Required: --url, --model, --config.
      # Every other mixed.py option can be added or overridden, for example --api-key-env OPENAI_API_KEY,
      # --agentic-mode completions, --pd-state http://router:8790/router/stats, --out-dir results.
      exec python3 ${bench-share}/mixed.py \
        --trace ${bench-share}/traces/trace-r2-w960-s20261101.json \
        --pool ${bench-share}/pool.jsonl.xz \
        --tokenizer ${bench-share}/tokenizer.json \
        --warmup-s 60 --drain-s 120 --max-inflight 8 --inter-seed 20261213 --inter-gap-s 20 \
        --out-dir results \
        "$@"
    '';
  };

  bench-mock = pkgs.writeShellApplication {
    name = "bench-mock";
    runtimeInputs = [ python ];
    text = ''
      # Dry run: start the mock server, run a 90 s mixed-load window against it, print the table.
      # Proves the client, the pool, the summary, the sanitizer and the table work. The numbers mean nothing.
      port=''${BENCH_MOCK_PORT:-18089}
      out=''${1:-bench-mock-results}
      python3 ${bench-share}/mock.py "$port" &
      mock=$!
      trap 'kill $mock 2>/dev/null || true' EXIT
      for _ in $(seq 50); do
        python3 -c "import socket,sys; socket.create_connection(('127.0.0.1', $port), 1)" 2>/dev/null && break
        sleep 0.2
      done
      python3 ${bench-share}/mixed.py \
        --trace ${bench-share}/traces/trace-mock.json \
        --pool ${bench-share}/pool.jsonl.xz \
        --tokenizer ${bench-share}/tokenizer.json \
        --url "http://127.0.0.1:$port/v1" --model mock --config mock \
        --warmup-s 10 --drain-s 60 --max-inflight 8 --inter-seed 20261213 --inter-gap-s 20 \
        --out-dir "$out"
      for f in "$out"/mock-*.summary.json; do
        case "$f" in *.shared.json) continue ;; esac
        python3 ${bench-share}/sanitize.py "$f"
      done
      python3 ${bench-share}/table.py "$out"/mock-*.summary.shared.json
    '';
  };

  bench-table = pkgs.writeShellApplication {
    name = "bench-table";
    runtimeInputs = [ python ];
    text = ''exec python3 ${benchSrc}/table.py "$@"'';
  };

  bench-sanitize = pkgs.writeShellApplication {
    name = "bench-sanitize";
    runtimeInputs = [ python ];
    text = ''exec python3 ${benchSrc}/sanitize.py "$@"'';
  };

  # llm-inference-bench has no license file: Nix downloads it from upstream on your machine; we do not ship it.
  llmDecodeBench = pkgs.fetchurl {
    name = "llm_decode_bench-v0.7.7.py";
    url = "https://raw.githubusercontent.com/local-inference-lab/llm-inference-bench/c71ec1f2b34a4f1c8f702f1750ccd70da0e389e2/llm_decode_bench.py";
    sha256 = "12ff23289c8d8d4741a261ae2fb95aa3bb9b83e85732d8665011a0d0617f1dbe";
  };
  lmPython = pkgs.python3.withPackages (ps: [
    ps.httpx
    ps.rich
    ps.psutil
  ]);

  bench-localmaxxing = pkgs.writeShellApplication {
    name = "bench-localmaxxing";
    runtimeInputs = [
      lmPython
      pkgs.coreutils
      pkgs.curl
    ];
    text = ''
      export LLM_DECODE_BENCH_PY=${llmDecodeBench}
      export PYTHON=${lmPython}/bin/python3
      exec bash ${benchSrc}/localmaxxing.sh "$@"
    '';
  };
in
{
  inherit
    bench-pool
    bench-share
    bench-mixed
    bench-mock
    bench-table
    bench-sanitize
    bench-localmaxxing
    ;
  bench-tokenizer = tokenizer;
  # A small pool (7 x 3000 + 64000 tokens) for the flake check: same builder, quick to build twice.
  bench-pool-small = mkPool {
    name = "bench-pool-small";
    docTokens = "3000,3000,3000,3000,3000,3000,3000,64000";
  };
}
