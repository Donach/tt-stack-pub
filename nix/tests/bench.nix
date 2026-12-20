{
  pkgs,
  lib,
  tt-stack-pub,
}:

# Offline check of the public benchmark suite (bench/). No GPU, no model, no network in the build sandbox
# (the vLLM sources and the tokenizer are fixed-output fetches).
#
# 1. The published pool builds and has the published sha256 (bench-pool fails otherwise). Its document lengths
#    regenerate the published traces byte for byte (trace hash 9120a865930c7f80 for the measured window).
# 2. The pool builder is deterministic: build the small variant again here and compare it with bench-pool-small.
# 3. mixed.py runs a short window against mock.py and writes a summary; sanitize.py strips the endpoint, a planted
#    IP address, a host:port and a planted host name; the result passes the JSON schema; table.py prints it.
# 4. sanitize.py also cleans a llm-inference-bench style record (server, hostname, uname).
let
  system = "x86_64-linux";
  src = tt-stack-pub.outPath or tt-stack-pub;
  b = tt-stack-pub.packages.${system};
  python = pkgs.python3.withPackages (ps: [
    ps.aiohttp
    ps.tokenizers
    ps.jsonschema
  ]);
in
pkgs.runCommand "bench-check"
  {
    nativeBuildInputs = [
      python
      pkgs.curl
    ];
    share = b.bench-share;
    small = b.bench-pool-small;
    inherit (b.bench-pool-small) vllmSrc vllmRev tokenizer;
  }
  ''
    set -euo pipefail
    cd $TMPDIR
    S=$share

    echo "== 1. published pool and traces"
    python3 - "$S" <<'PY'
    import json, sys
    sys.path.insert(0, sys.argv[1])
    import traffic_lib as T
    meta, docs = T.load_pool(sys.argv[1] + "/pool.jsonl.xz")
    assert [len(d) for d in docs] == list(T.AGENT_V1_DOC_TOKENS), [len(d) for d in docs]
    assert meta["schema"] == "traffic-tokpool-v1" and meta["head_doc"] == 7
    head = json.dumps(meta)
    for bad in ("/home/", "/mnt/", "/nix/store", "/tmp/", "/build/"):
        assert bad not in head, bad
    for name, rate, win, seed in (("trace-r2-w960-s20261101.json", 2.0, 960.0, 20261101),
                                  ("trace-mock.json", 8.0, 90.0, 7)):
        pub = json.load(open(f"{sys.argv[1]}/traces/{name}"))
        new = T.make_trace(rate, win, seed, 1.0, docs)
        assert new["sessions"] == pub["sessions"], name
        print(name, T.trace_hash(pub))
    assert T.trace_hash(json.load(open(sys.argv[1] + "/traces/trace-r2-w960-s20261101.json"))) == "9120a865930c7f80"
    print("pool", meta["sha256"], "content", meta["content_sha256"])
    PY

    echo "== 2. builder determinism (small variant, built twice)"
    python3 $S/pool/build_pool.py --src $vllmSrc --src-rev $vllmRev --tokenizer $tokenizer \
      --doc-tokens 3000,3000,3000,3000,3000,3000,3000,64000 --out small2.jsonl.xz > /dev/null
    cmp $small/pool.jsonl.xz small2.jsonl.xz
    echo "small pool identical: $(sha256sum small2.jsonl.xz | cut -d' ' -f1)"

    echo "== 3. mixed.py dry run against mock.py"
    python3 $S/traffic_lib.py trace --pool $S/pool.jsonl.xz --rate 12 --window-s 20 --seed 7 --out t20.json
    python3 $S/mock.py 18089 --pp 200000 --tg 3000 &
    mock=$!
    for _ in $(seq 100); do curl -sf http://127.0.0.1:18089/state > /dev/null && break; sleep 0.1; done
    export BENCH_KEY=dummy-key
    python3 $S/mixed.py --trace t20.json --pool $S/pool.jsonl.xz --tokenizer $S/tokenizer.json \
      --url http://127.0.0.1:18089/v1 --model mock --config check --api-key-env BENCH_KEY \
      --pd-state http://127.0.0.1:18089/router/stats --pd-poll-s 1 \
      --warmup-s 2 --drain-s 30 --inter-gap-s 3 --out-dir out \
      --note "planted 192.0.2.7 and gpu-box-17 and api.example.org:8443"
    kill $mock
    summ=$(ls out/check-*.summary.json)
    if grep -q "dummy-key" out/*; then echo "API key leaked into the output" >&2; exit 1; fi
    if grep -q "127.0.0.1" "$summ"; then echo "endpoint URL in the summary" >&2; exit 1; fi
    python3 $S/sanitize.py "$summ" -o shared.json --redact gpu-box-17
    python3 $S/sanitize.py --check shared.json --redact gpu-box-17
    for bad in 192.0.2.7 gpu-box-17 api.example.org; do
      if grep -q "$bad" shared.json; then echo "sanitizer left $bad" >&2; exit 1; fi
    done
    python3 - <<'PY'
    import json
    r = json.load(open("shared.json"))
    s = r["summary"]
    assert s["all"]["requests_submitted"] > 0 and s["all"]["requests_ok"] == s["all"]["requests_submitted"], s["all"]
    assert s["agentic"]["requests_ok"] > 0 and s["interactive"]["requests_ok"] > 0
    assert r["sampling"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert r["max_inflight_cap"] == 8 and r["slo_owner"] == {"ttft_max_s": 5.0, "tg_min_tok_s": 70.0}
    assert r["pd_state_polled"] is True and r["pd_route_delta_whole_run"]["routes"]["mock"] >= s["all"]["requests_ok"]
    PY
    python3 $S/table.py shared.json

    echo "== 4. sanitizer on a llm-inference-bench style record"
    cat > lm.json <<'JSON'
    {"metadata": {"version": "0.7.7", "server": "10.11.12.13:8790", "temperature": 0.6},
     "startup_diagnostics": {"server_url": "http://10.11.12.13:8790", "hostname": "lab-box-3",
                             "uname": "Linux lab-box-3 6.18 x86_64", "env": {"X": "1"}},
     "event_log": ["10:33:12 cell start C=1 ctx=64k on lab-box-3"],
     "summary_table": {"0": {"1": 206.5}}}
    JSON
    python3 $S/sanitize.py lm.json -o lm.shared.json
    python3 $S/sanitize.py --check lm.shared.json --redact lab-box-3
    if grep -q "10.11.12.13\|lab-box-3" lm.shared.json; then echo "sanitizer left a host" >&2; exit 1; fi

    mkdir -p $out
    cp shared.json lm.shared.json $out/
    echo "bench-check: ok"
  ''
