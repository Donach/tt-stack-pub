#!/usr/bin/env python3
"""Build the frequency-ranked token list behind QWEN36_MTP_DRAFT_VOCAB (FR-Spec style reduced draft head).

Counts token frequencies over a general text corpus tokenized with the SERVED tokenizer, writes the ids
ranked by count (most frequent first) as int32 .npy, and a provenance .json with the corpus, sizes, the
tokenizer sha256 and the held-out coverage at several N. The runtime (tt/mtp_draft_vocab.py) takes the
special tokens first, then the top ranks until it has exactly N ids.

Corpus (none of it is a bench prompt; the GSM8K / equiv / retrieval prompts are not used):
  slimpajama   DKYoon/SlimPajama-6B train/0.parquet   (web, books, github, arxiv, wiki, stackexchange)
  ultrachat    HuggingFaceH4/ultrachat_200k train_sft/0.parquet  (chat turns, user + assistant)
  openr1       open-r1/OpenR1-Math-220k train/0.parquet  (long reasoning traces: `generations`)
Held out (coverage only, never counted):
  slimpajama   test/0.parquet;  ultrachat  test_sft/0.parquet;  openr1  train/1.parquet

  python3 bench/mtp/build_draft_vocab.py --data /tmp/dv/data --tokenizer /tmp/dv/tok/tokenizer.json \
      --out patches/prod-local-metal/models/demos/blackhole/qwen36/tt/draft_vocab/thinkingcap-freq-rank
"""
import argparse
import datetime
import hashlib
import json
import os

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--out", required=True, help="path prefix: <out>.npy + <out>.json")
ap.add_argument("--tokens-per-source", type=int, default=40_000_000)
ap.add_argument("--heldout-per-source", type=int, default=2_000_000)
ap.add_argument("--keep", type=int, default=65536, help="ranked ids written (runtime N <= this)")
ap.add_argument("--vocab", type=int, default=248320)
cli = ap.parse_args()

TRAIN = {
    "slimpajama": ("sp_train0.parquet", "DKYoon/SlimPajama-6B train/0.parquet"),
    "ultrachat": ("uc_train0.parquet", "HuggingFaceH4/ultrachat_200k train_sft/0.parquet"),
    "openr1": ("r1_0.parquet", "open-r1/OpenR1-Math-220k train/0.parquet"),
}
HELDOUT = {
    "slimpajama": ("sp_test0.parquet", "DKYoon/SlimPajama-6B test/0.parquet"),
    "ultrachat": ("uc_test0.parquet", "HuggingFaceH4/ultrachat_200k test_sft/0.parquet"),
    "openr1": ("r1_1.parquet", "open-r1/OpenR1-Math-220k train/1.parquet"),
}


def texts(fname):
    pf = pq.ParquetFile(os.path.join(cli.data, fname))
    for batch in pf.iter_batches(batch_size=256):
        cols = batch.to_pydict()
        if "text" in cols:
            yield from (t for t in cols["text"] if t)
        elif "generations" in cols:
            for gens in cols["generations"]:
                yield from (g for g in (gens or []) if g)
        elif "messages" in cols:
            for msgs in cols["messages"]:
                yield from (m["content"] for m in (msgs or []) if m.get("content"))


def count(fname, budget, tok):
    c = np.zeros(cli.vocab, dtype=np.int64)
    n = 0
    buf = []

    def flush():
        nonlocal n
        for enc in tok.encode_batch(buf, add_special_tokens=False):
            ids = np.asarray(enc.ids, dtype=np.int64)
            np.add(c, np.bincount(ids, minlength=cli.vocab), out=c)
            n += ids.size
        buf.clear()

    for t in texts(fname):
        buf.append(t)
        if len(buf) >= 512:
            flush()
            if n >= budget:
                break
    if buf and n < budget:
        flush()
    return c, n


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


tok = Tokenizer.from_file(cli.tokenizer)
specials = sorted(a["id"] for a in json.load(open(cli.tokenizer))["added_tokens"])
train = np.zeros(cli.vocab, dtype=np.int64)
train_n = {}
for src, (f, _) in TRAIN.items():
    c, n = count(f, cli.tokens_per_source, tok)
    # pooled counts; every source gets the same token budget, so web text does not drown chat/reasoning
    train += c
    train_n[src] = n
    print(f"train {src}: {n} tokens", flush=True)
held = {}
held_n = {}
for src, (f, _) in HELDOUT.items():
    held[src], held_n[src] = count(f, cli.heldout_per_source, tok)
    print(f"heldout {src}: {held_n[src]} tokens", flush=True)

order = np.lexsort((np.arange(cli.vocab), -train))  # count desc, id asc on ties
ranked = order[: cli.keep].astype(np.int32)


def subset(N):
    """The runtime rule (mtp_draft_vocab.select_ids): specials first, then ranks, exactly N ids."""
    s = set(specials)
    for i in order:
        if len(s) >= N:
            break
        s.add(int(i))
    return np.array(sorted(s), dtype=np.int64)


cov = {}
for N in (4096, 8192, 16384, 32768, 65536):
    ids = subset(N)
    row = {}
    for src in held:
        row[src] = round(float(held[src][ids].sum() / max(1, held[src].sum())), 5)
    tot = sum(held.values())
    row["all_equal_weight"] = round(float(np.mean([row[s] for s in held])), 5)
    row["all_pooled"] = round(float(tot[ids].sum() / tot.sum()), 5)
    cov[N] = row
    print(f"coverage N={N}: {row}", flush=True)

os.makedirs(os.path.dirname(cli.out), exist_ok=True)
np.save(cli.out + ".npy", ranked)
prov = {
    "what": "token ids ranked by corpus frequency (most frequent first), for QWEN36_MTP_DRAFT_VOCAB",
    "built_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
    "builder": "bench/mtp/build_draft_vocab.py",
    "file": os.path.basename(cli.out) + ".npy",
    "dtype": "int32",
    "length": int(ranked.size),
    "npy_sha256": sha256(cli.out + ".npy"),
    "tokenizer": {
        "source": "bottlecapai/ThinkingCap-Qwen3.8-27B-FP8 rev e55ba7f6678f02501f5310297d7f5de7c9a243ee tokenizer.json "
        "(same sha256 as /var/lib/models/bfpq/ckpt-G2/tokenizer.json, the served packed-G2 checkpoint)",
        "sha256": sha256(cli.tokenizer),
        "vocab_size_config": cli.vocab,
        "special_ids": specials,
        "eos_ids_generation_config": [248046, 248044],
    },
    "corpus_train": {s: {"source": TRAIN[s][1], "tokens": int(train_n[s])} for s in TRAIN},
    "corpus_heldout": {s: {"source": HELDOUT[s][1], "tokens": int(held_n[s])} for s in HELDOUT},
    "tokenization": "raw text, add_special_tokens=False, no chat template; ultrachat = every message content; "
    "openr1 = every `generations` entry",
    "tokens_seen_nonzero": int((train > 0).sum()),
    "coverage_heldout": {str(k): v for k, v in cov.items()},
    "runtime_rule": "specials (added_tokens, incl. EOS 248044/248046) first, then ranks in order until exactly N; "
    "sorted ascending by token id so the reduced argmax tie rule (lowest sub-index) = lowest token id",
    "not_bench_prompts": "no GSM8K, equiv, retrieval or sweep prompt is in the corpus",
}
with open(cli.out + ".json", "w") as f:
    json.dump(prov, f, indent=1)
print(json.dumps(prov["coverage_heldout"]))
