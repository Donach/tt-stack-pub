# bench: the public benchmark suite

How to run it, what it measures and how to share results: [docs/benchmarking.md](../docs/benchmarking.md).

| File | What it is |
|---|---|
| `mixed.py` | The mixed-load client: agentic sessions + interactive chats against one OpenAI-compatible URL, 8 requests in flight at most. Writes `*.summary.json`, `*.requests.jsonl`, `*.pdstate.jsonl`. |
| `traffic_lib.py` | Trace generator (agentic-pd-v1 profile), pool reader and statistics. `python3 traffic_lib.py trace ...` regenerates a trace. |
| `mock.py` | Mock OpenAI-compatible streaming server for dry runs. Its numbers mean nothing. |
| `table.py` | Markdown table from summary files. |
| `sanitize.py` | Removes URLs, host names and IP addresses from a summary (mixed load or decode matrix) and checks it against the schema. |
| `localmaxxing.sh` | Downloads, checks (sha256) and runs llm-inference-bench v0.7.7 with our decode matrix. The tool has no license file; it is not in this repository. |
| `pool/build_pool.py` | Builds the public token pool from the vLLM sources at a pinned commit and the Qwen3.8-27B tokenizer. |
| `traces/trace-r2-w960-s20261101.json` | The measured window: 32 sessions, 622 turns, 960 s, trace hash `9120a865930c7f80`. |
| `traces/trace-mock.json` | The dry-run window: 12 sessions, 164 turns, 90 s, trace hash `e43297930a69ab7f`. |
| `schema/mixed-load-window-v1.schema.json` | JSON Schema of a shared (sanitized) mixed-load summary. |
| `default.nix` | Nix packages: `bench-pool`, `bench-mixed`, `bench-mock`, `bench-table`, `bench-sanitize`, `bench-localmaxxing`. |

## The public token pool

- Schema `traffic-tokpool-v1`: line 1 is a JSON header, then one JSON list of token ids per document, xz-compressed.
- 8 documents of 150,256 / 158,633 / 157,225 / 156,452 / 152,069 / 157,254 / 145,793 / 147,066 tokens. These are the token counts of the pool that the published traces were generated for, so the traces replay unchanged.
- Text: coding-agent style transcripts (a task, tool calls, file contents, short notes) over source files of [vLLM](https://github.com/vllm-project/vllm) at commit `5df63a7203cdb9328d824a27b682e77c7b9928be` (Apache-2.0). Document 7 starts with a system prompt and tool definitions, then the vLLM documentation. It gives the shared heads.
- Special-token strings in the source text (for example `<|im_start|>`) are broken with a space, so they tokenize as plain text.
- Tokenizer: `tokenizer.json` of `wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16` at revision `cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4`, sha256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`.
- `pool.jsonl.xz` sha256 `938bb7fdebf62aff74332e7e1d8e1cd23e98ba405f53735a2472401e147ee685`; content (decompressed) sha256 `c1230331db73ca09f865aba032687dbb861a0ffbafcfee518ca6ce5123e78392`.

The pool that our published mixed-load records used is private. It is a different text with the same document lengths. See the comparability warnings in [docs/benchmarking.md](../docs/benchmarking.md#comparability-warnings).

## Check

`nix build .#checks.x86_64-linux.bench` builds the pool, checks its sha256 and the trace hashes, builds a small pool twice to prove the builder is deterministic, runs `mixed.py` against `mock.py`, and checks that `sanitize.py` removes planted addresses and host names.
