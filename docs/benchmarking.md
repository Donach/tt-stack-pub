# Benchmarking: measure your setup, then the P/D split

This page explains the public benchmark suite in [`bench/`](../bench/). Use it to measure the large language model (LLM) server that you run now. Then use it to measure the prefill/decode (P/D) split from this repository on your hardware. Share both results.

The main test is the **mixed load**. It sends long agentic coding sessions and short interactive chats to one OpenAI-compatible endpoint at the same time. It is our headline measurement because it puts prefill and decode in competition, as real use does.

## Words on this page

- **Prefill**: the server reads the prompt and fills the key-value (KV) cache. Long prompts make prefill slow.
- **Decode**: the server writes the answer, one step at a time.
- **P/D split**: prefill runs on one set of accelerators (here, Tenstorrent cards) and decode runs on another (here, RTX GPUs). See [architecture.md](architecture.md).
- **TTFT**: time to first token. The time from when the client sends a request to the first answer token.
- **TG/user**: token generation speed of one request, in tokens per second (tok/s), after its first token.
- **Owner SLO**: our service-level objective. A request passes when TTFT is 5 s or less **and** TG/user is 70 tok/s or more. Failed and timed-out requests count as misses.
- **MTP**: multi-token prediction (speculative decoding). One decode step can give more than one token.
- **Token pool**: a file of token ids that the client cuts prompts from. It holds no secrets and is built from public source code.
- **Trace**: a file that says when each session starts, how long each prompt is, and how many tokens each answer can have. It holds no text.

## Run it on your current setup first

Measure the server that you use now before you try the split. This is your **baseline**. Without it, a number from the split has nothing to compare with.

1. Run the mixed load against your current endpoint, with `--config baseline`.
2. Set up the P/D split ([deploy.md](deploy.md)) and pass the gates in [verification.md](verification.md).
3. Run the same mixed load against the split, with `--config pd-split`.
4. Use the same model, the same quantization if you can, and the same client machine for both runs.
5. Sanitize both summaries and share them (see [Share your results](#share-your-results)).

## How to run it with Nix

You need Nix with flakes. The first run downloads the vLLM sources (pinned commit) and the tokenizer (about 20 MB), and builds the token pool. The pool build takes about 15 s.

Dry run first. It starts a mock server on 127.0.0.1:18089 and runs a 90 s window against it. It proves that the client, pool, sanitizer and table work. Its numbers mean nothing.

```sh
nix run .#bench-mock
```

Run the mixed load against your endpoint. A run takes 18 minutes: 60 s warm-up, 900 s measured, 120 s drain.

```sh
# baseline: your current server
nix run .#bench-mixed -- --url http://SERVER:8000/v1 --model MODEL_NAME --config baseline

# the P/D split (optional: --pd-state polls the router's read-only stats for route counters)
nix run .#bench-mixed -- --url http://ROUTER:8790/v1 --model qwen3.8-27b-tt --config pd-split \
  --pd-state http://ROUTER:8790/router/stats
```

Useful options (all other `bench/mixed.py` options also work):

| Option | Default | Use |
|---|---|---|
| `--api-key-env VAR` | none | Name of an environment variable that holds the API key. The client sends it as `Authorization: Bearer`. It never writes the key to a file. |
| `--agentic-mode chat` or `completions` | `chat` | `chat` sends `/v1/chat/completions` (system = shared head, user = session text). `completions` sends `/v1/completions` with one text prompt. |
| `--pd-state URL` | none | Poll the P/D router's `/router/stats` for route counters. Leave it out for other servers. |
| `--out-dir DIR` | `results` | Where the three output files go. |
| `--note TEXT` | empty | Free text in the summary. Do not put host names or addresses in it. |

The wrapper keeps the published defaults: `--warmup-s 60 --drain-s 120 --max-inflight 8 --inter-seed 20261213 --inter-gap-s 20`, trace `trace-r2-w960-s20261101.json`, sampling temperature 1.0, top_p 0.95, top_k 20. Do not change them if you want to compare with our numbers.

Each run writes three files:

- `CONFIG-TIME.summary.json`: the result. This is the file to share, after sanitizing.
- `CONFIG-TIME.requests.jsonl`: one row per request. A raw log: do not share it.
- `CONFIG-TIME.pdstate.jsonl`: router snapshots (empty without `--pd-state`). A raw log: do not share it.

Print a table of several runs:

```sh
nix run .#bench-table -- results/baseline-*.summary.json results/pd-split-*.summary.json
```

## How to run it without Nix

You need Python 3.10 or later, `curl` and `sha256sum`.

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install aiohttp tokenizers jsonschema

# 1. the tokenizer (Qwen3.8-27B), pinned by revision and checked by hash
curl -fL -o tokenizer.json \
  https://huggingface.co/wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16/resolve/cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4/tokenizer.json
echo "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523  tokenizer.json" | sha256sum -c

# 2. the vLLM sources at the pinned commit (Apache-2.0)
REV=5df63a7203cdb9328d824a27b682e77c7b9928be
curl -fL https://github.com/vllm-project/vllm/archive/$REV.tar.gz | tar xz

# 3. the token pool
python3 bench/pool/build_pool.py --src vllm-$REV --src-rev $REV --tokenizer tokenizer.json --out pool.jsonl.xz
sha256sum pool.jsonl.xz

# 4. a dry run against the mock server, then the real run
python3 bench/mock.py 18089 &
python3 bench/mixed.py --trace bench/traces/trace-mock.json --pool pool.jsonl.xz --tokenizer tokenizer.json \
  --url http://127.0.0.1:18089/v1 --model mock --config mock --warmup-s 10 --drain-s 60 --out-dir mock-results
kill %1

python3 bench/mixed.py --trace bench/traces/trace-r2-w960-s20261101.json --pool pool.jsonl.xz \
  --tokenizer tokenizer.json --url http://SERVER:8000/v1 --model MODEL_NAME --config baseline \
  --warmup-s 60 --drain-s 120 --max-inflight 8 --inter-seed 20261213 --inter-gap-s 20 --out-dir results
```

The published pool has these hashes:

| Hash | Value |
|---|---|
| `pool.jsonl.xz` sha256 | `938bb7fdebf62aff74332e7e1d8e1cd23e98ba405f53735a2472401e147ee685` |
| content sha256 (after xz decompression) | `c1230331db73ca09f865aba032687dbb861a0ffbafcfee518ca6ce5123e78392` |

Nix builds the pool with Python 3.14 and `tokenizers` 0.23.2. Another xz library can give a different file sha256 for the same content. The summary records both hashes (`pool_sha256`, `pool_content_sha256`). The content sha256 must match. If it does not match, your pool is different, and your result is not comparable.

## What the mixed load does

The mixed load runs one 16-minute window (960 s) of two request classes. One client-side limit of 8 requests in flight applies to both classes together.

**Agentic sessions.** 32 coding-agent sessions arrive at 2 sessions per minute. Each session has several turns. After each answer, the session waits a think/tool time, then sends a longer prompt: the old prompt, plus the answer, plus a new tool result. The trace holds 622 turns. Prompt sizes go from 4,432 to 126,284 tokens, with a median of about 62k tokens. Each answer can have up to the trace's output budget (median 259 tokens, maximum 4,096). Sessions in one family share the same first 12,288 tokens (coding) or 3,072 tokens (chat), as agents share a system prompt and tool list. A prefix cache can use this.

The session shape is the agentic-pd-v1 profile. Its percentiles are in [`bench/traffic_lib.py`](../bench/traffic_lib.py). The trace is generated from a fixed seed, so every system gets the same sessions.

**Interactive chats.** Single requests arrive at random (Poisson) times, one every 20 s on average (62 requests in the window). Each prompt is new: a unique code, a question, and 200 to 2,000 tokens of pool text. Each answer can have up to 300 tokens.

**Why this is the headline measurement.** Long agentic prompts need a lot of prefill. Interactive users need a fast first token and a steady decode speed. On one server, a long prefill delays every answer that decodes at the same time. The mixed load shows that cost. A single-request test cannot show it.

**What the summary reports**, per class and for all requests:

- requests sent, completed, failed and timed out;
- TTFT p50/p95, from send, and also including the time queued in the client;
- TG/user p50 and the slow tail p10;
- the longest pause between two chunks of one answer;
- output tok/s of all requests together in the measured 900 s;
- the share of requests that meet the owner SLO.

Our published mixed-load results are in [`benchmarks/`](../benchmarks/README.md): `mixed-load-split-2026-12-13.json` and `mixed-load-tt-only-2026-12-13.json`. Read [Comparability warnings](#comparability-warnings) before you compare with them.

## Best-case numbers

These numbers are **best case**. Each comes from one test type with a light, controlled load. They show the upper limit of the hardware and the configuration. They do not show what users get under the mixed load.

### Single-user decode speed against context length

Record: [`decode-vs-context-2026-12-15.json`](../benchmarks/decode-vs-context-2026-12-15.json). One request at a time, a fresh prompt, 700 forced output tokens, temperature 0.6, thinking on, through the gateway. Two to four shots per band.

| Prompt size (band) | ~8k | ~32k | ~64k | ~128k (91k–139k) | ~200k |
|---|---|---|---|---|---|
| Median decode speed, tok/s | 240 | 245 | 201 | 196 | 156 |
| Shots | 4 | 2 | 4 | 4 | 2 |

### Decode matrix (llm-inference-bench)

Records: [`localmaxxing-split-t06-2026-12-16.json`](../benchmarks/localmaxxing-split-t06-2026-12-16.json) (temperature 0.6, the main record) and [`localmaxxing-split-t0-2026-12-16.json`](../benchmarks/localmaxxing-split-t0-2026-12-16.json) (temperature 0). N users decode at the same time from a shared context, 30 s per cell, direct to the P/D router.

- Highest aggregate: 1,255 tok/s with 16 users at context 0 (79 tok/s per user), temperature 0.6.
- One user: 207 tok/s at context 0 and 211 tok/s at context 4k, temperature 0.6.
- Three 16-user cells (16k, 32k, 64k context) are capacity-limited: decode runs with `--max-num-seqs 8`.

### Prefill on the Tenstorrent host

Record: [`tt-prefill-2026-12-14.json`](../benchmarks/tt-prefill-2026-12-14.json). Cold prefill on the TT pair, one request at a time: about 5.0k tok/s at 1k tokens, about 7.7k tok/s at 4k–16k, about 4.9k tok/s at 200k.

### Production telemetry records

Record: [`telemetry-records-2026-12-20.json`](../benchmarks/telemetry-records-2026-12-20.json). These are **production telemetry records, best observed, not a controlled benchmark**. The router's telemetry kept them over production traffic and our own benchmark runs. They span every configuration that we ran since November 2026, not only the published one.

| Record | Value | Condition |
|---|---|---|
| RTX aggregate decode peak | 1,512 tok/s | 1 s window, during a benchmark run with production traffic on top |
| Fastest single answer | 319 tok/s | best single answer; short answers with high MTP acceptance give the highest values |
| Parallel decode streams | 16 | RTX requests that decode at the same time |
| Requests per minute | 83 | finished requests in a rolling 60 s |
| Largest prompt | 266,290 tokens | one request |
| Longest answer | 39,104 tokens | one request |
| TTFT on a 37k-token prompt | 0.471 s | a prefix-cache hit: most of the prompt was already cached |
| Totals | 105,916 requests, 77.6M output tokens, 597M prefilled tokens | all time |

The file also has a "request prefill" value of about 91k tok/s. It is **not** a prefill speed. It counts tokens as new that the TT prefix cache already held. The cold prefill peak is about 7.7k tok/s.

## Decode matrix: how to run it

The decode matrix uses llm-inference-bench v0.7.7 by local-inference-lab. **It has no license file.** We do not copy or ship it. `bench-localmaxxing` downloads the pinned file from its public repository on your machine, checks its sha256, and runs it with update checks off (`LLM_BENCH_NO_UPDATE_CHECK=1`). Read the upstream repository before you use it.

- File: `llm_decode_bench.py` at commit `c71ec1f2b34a4f1c8f702f1750ccd70da0e389e2` (tag v0.7.7).
- sha256: `12ff23289c8d8d4741a261ae2fb95aa3bb9b83e85732d8665011a0d0617f1dbe`.
- Our matrix: concurrency 1, 2, 4, 8, 16 × context 0, 4k, 16k, 32k, 64k, 128k; prefill 4k to 128k; 30 s cells.

```sh
nix run .#bench-localmaxxing -- --url http://SERVER:8000 --model MODEL_NAME --temperature 0.6 --out matrix.json
# without Nix (needs python3 with httpx, rich, psutil):
bash bench/localmaxxing.sh --url http://SERVER:8000 --model MODEL_NAME --temperature 0.6 --out matrix.json
```

Use temperature 0.6. At temperature 0, greedy decoding repeats itself. The bench's repetition guard then voids the cell ("loop"). In our temperature-0 run, 11 of 30 cells were voided.

A run takes about 30 minutes. Sanitize the output before you share it: `nix run .#bench-sanitize -- matrix.json`.

## Comparability warnings

Read these before you compare two results.

1. **Pool difference.** Our published mixed-load numbers were measured with our private token pool. The public pool has the same shape: 8 documents with the same token counts, so the same trace and the same prompt sizes. Its text is different (vLLM source code). Text changes MTP acceptance and prefix-cache hits, so it can change decode speed and TTFT. A rerun of the mixed load with the public pool on our hardware is pending. Until then, compare your baseline with your split, not with our published file.
2. **Gateways can drop usage stats.** Some gateways do not forward vLLM `continuous_usage_stats`. A tool that then counts stream chunks undercounts tokens, because with MTP one chunk can carry several tokens. The mixed-load client takes `completion_tokens` from the final usage block, so it is not affected. The decode matrix is affected: run it direct to the server or router.
3. **Temperature 0 loops.** At temperature 0, models can repeat text. The decode matrix voids such cells. Do not compare a temperature-0 matrix with a temperature-0.6 matrix cell for cell.
4. **Other traffic.** Live production traffic overlapped all our runs. Say in your report if other traffic shared your server.
5. **Capacity cells.** "cap" cells in the matrix depend on `--max-num-seqs` and KV cache size, not only on the hardware. State both.
6. **Text prompts are re-tokenized.** The client decodes token ids to text and the server tokenizes the text again. With a different tokenizer, prompt sizes change. The summary records the server's `prompt_tokens`.
7. **Thinking counts.** In chat mode, reasoning tokens count as output tokens. Turning thinking off changes the output length and the speed. Say which you used.
8. **Two TTFT values.** `ttft_s` starts when the client sends the request. `ttft_incl_queue_s` also includes time in the client queue (8 requests in flight at most). Compare the same field.
9. **Small n.** Best-case records have 1 to 4 samples per cell or band. Treat them as directional.
10. **Quantization.** Different weights (for example int4 W4A16 compared with NVFP4) change speed and acceptance. Name the checkpoint and quantization.

## Share your results

1. Sanitize each summary. The sanitizer removes URLs, host names and IP addresses, and checks the result against [`bench/schema/mixed-load-window-v1.schema.json`](../bench/schema/mixed-load-window-v1.schema.json).

   ```sh
   nix run .#bench-sanitize -- results/baseline-TIME.summary.json --redact MY-HOST-NAME
   nix run .#bench-sanitize -- --check results/baseline-TIME.summary.shared.json
   ```

2. Read the `.shared.json` file yourself before you post it.
3. Open an issue with the **Benchmark result** template. Give hardware, software, model and quantization, baseline or split, and attach the sanitized summary JSON.

Do not share `*.requests.jsonl` or `*.pdstate.jsonl`. They are raw logs.
