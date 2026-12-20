#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the public token pool (schema traffic-tokpool-v1) for the mixed-load benchmark.

The pool has 8 documents. Each document is a coding-agent style transcript: a user task, assistant notes, and tool
calls whose results are source files of a pinned, openly licensed repository (vLLM, Apache-2.0). Document 7 is the
head document: it starts with a system prompt and tool definitions, followed by the repository's documentation. The
mixed-load client takes the shared "coding" head from its first 12288 tokens and the "chat" head from tokens
60000..63072 (bench/traffic_lib.py family_heads).

Each document is tokenized with the Qwen3.8-27B tokenizer and cut to an exact token count. The default counts are
the counts of the pool that the published traces were generated for (traffic_lib.AGENT_V1_DOC_TOKENS), so the
published traces replay unchanged.

The output is deterministic: sorted file lists, no time stamps, no absolute paths, fixed xz settings.

Usage:
  build_pool.py --src <vllm checkout> --src-rev <commit> --tokenizer tokenizer.json --out pool.jsonl.xz
  build_pool.py ... --doc-tokens 3000,3000,3000,3000,3000,3000,3000,64000   (a small variant for tests)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import traffic_lib as T  # noqa: E402

TOKENIZER_ID = "wasifb/ThinkingCap-Qwen3.8-27B-AutoRound-W4A16@cbbc1a94ae04ac0d4b1a6af0883e33f8c12eb8e4/tokenizer.json"
SOURCE_REPO = "https://github.com/vllm-project/vllm"
SOURCE_LICENSE = "Apache-2.0"

# One group of source directories per document. Files are read in sorted order until the document is long enough.
DOC_DIRS = [
    ["vllm/v1/core", "vllm/v1/engine", "vllm/v1/executor", "vllm/v1/sample", "vllm/v1/spec_decode"],
    ["vllm/v1/worker"],
    ["vllm/v1/attention"],
    ["vllm/model_executor/layers"],
    ["vllm/entrypoints"],
    ["vllm/distributed"],
    ["csrc"],
    ["docs", "vllm/config"],  # the head document
]
EXTS = (".py", ".md", ".cu", ".cuh", ".cpp", ".h", ".hpp")
MIN_BYTES, MAX_BYTES = 400, 60_000

SYSTEM_PROMPT = """You are a coding agent that works inside a software repository. You help a developer read, explain, \
review and change code. You work in turns. In each turn you either call one tool or answer the developer.

Rules:
1. Read before you write. Open every file that you plan to change, and read the code that calls it.
2. Keep changes small. Change only the lines that the task needs. Do not reformat unrelated code.
3. Say what you do not know. If a fact is not in the files that you read, say so and name the file to check.
4. Do not invent file names, function names, flags or results. Use grep to find a name before you use it.
5. Run the tests that cover a change. Report the command and its result.
6. When the task is a review, list each finding with the file, the line and the reason.
7. Use plain language. Write short sentences. Define a term the first time that you use it.
8. Never print secrets. Never send data to a network address that the developer did not give you.

Output format:
- A tool call is one line: [tool_call] <name> <JSON arguments>.
- The tool result follows between [tool_result] and [/tool_result].
- An answer to the developer starts with [assistant].
"""

TOOLS = [
    {"name": "read_file", "description": "Return the text of one file in the repository.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path from the "
                    "repository root."}}, "required": ["path"]}},
    {"name": "grep", "description": "Search the repository for a regular expression. Returns path:line:text rows.",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string",
                    "description": "Directory to search."}, "max_results": {"type": "integer"}},
                    "required": ["pattern"]}},
    {"name": "list_dir", "description": "List the files and directories in one directory.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "run_command", "description": "Run a shell command in the repository root and return its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer"}},
                    "required": ["command"]}},
    {"name": "edit_file", "description": "Replace one exact string in a file with another string.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                    "new": {"type": "string"}}, "required": ["path", "old", "new"]}},
]

FOLLOW_UPS = [
    "Which part of this code runs on every request, and which part runs only at start-up?",
    "Where are the inputs checked? List the checks that you found so far.",
    "What happens when this code gets an empty input? Point to the lines.",
    "Is there state that two requests share here? Explain how it is protected.",
    "Which of these functions would you test first, and why?",
    "Summarize the data flow through the files that you read so far, in five steps or fewer.",
    "Are there configuration values that change the behaviour of this code? Name them.",
    "Find one place where an error is handled, and say what the caller sees.",
]

DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)|"
                    r"^(?:__global__\s+|static\s+|inline\s+|template\s*<[^>]*>\s*)*[A-Za-z_][\w:<>,\s\*&]*?\s+"
                    r"\**([A-Za-z_]\w*)\s*\([^;]*$")


def list_files(src, dirs):
    out = []
    for d in dirs:
        root = os.path.join(src, d)
        for dp, dn, fn in os.walk(root):
            dn.sort()
            for f in sorted(fn):
                if not f.endswith(EXTS):
                    continue
                p = os.path.join(dp, f)
                n = os.path.getsize(p)
                if MIN_BYTES <= n <= MAX_BYTES:
                    out.append(os.path.relpath(p, src))
    return sorted(out)


def neutralize(text, specials):
    """Break special-token strings (for example '<|im_start|>') so they tokenize as plain text."""
    for s in specials:
        if s in text:
            text = text.replace(s, s[0] + " " + s[1:])
    return text


def names_in(text):
    seen = []
    for ln in text.splitlines():
        m = DEF_RE.match(ln)
        if m:
            n = m.group(1) or m.group(2)
            if n and n not in seen and n not in ("if", "for", "while", "switch", "return"):
                seen.append(n)
    return seen


def grep_rows(files, texts, name, limit=12):
    rows = []
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    for p in files:
        for i, ln in enumerate(texts[p].splitlines(), 1):
            if pat.search(ln):
                rows.append(f"{p}:{i}:{ln.strip()[:160]}")
                if len(rows) >= limit:
                    return rows
    return rows


def transcript(doc_i, files, texts, short_rev, head):
    """Yield the text segments of one document, in order."""
    group = ", ".join(f"`{d}`" for d in DOC_DIRS[doc_i])
    if head:
        yield "[system]\n" + SYSTEM_PROMPT + "\n[tools]\n" + json.dumps(TOOLS, indent=1, sort_keys=True) + "\n\n"
        yield (f"[project]\nRepository: vllm-project/vllm at commit {short_rev} ({SOURCE_LICENSE}). The project "
               f"documentation follows. Treat it as background for every task in this session.\n\n")
    yield (f"[user]\nTask: read the code in {group} of the vLLM repository (commit {short_rev}) and explain how it "
           f"works. Read the files one by one. After each file, note what it defines and what to read next.\n\n")
    seen_dirs = set()
    for k, p in enumerate(files):
        d = os.path.dirname(p)
        if d not in seen_dirs:
            seen_dirs.add(d)
            entries = sorted(os.path.basename(x) for x in files if os.path.dirname(x) == d)
            yield (f"[tool_call] list_dir {json.dumps({'path': d})}\n[tool_result]\n" + "\n".join(entries)
                   + "\n[/tool_result]\n\n")
        yield f"[assistant]\nI will read `{p}`.\n\n[tool_call] read_file {json.dumps({'path': p})}\n[tool_result]\n"
        yield texts[p].rstrip("\n") + "\n[/tool_result]\n\n"
        names = names_in(texts[p])
        n_lines = texts[p].count("\n") + 1
        if names:
            shown = ", ".join(f"`{n}`" for n in names[:8])
            more = f" and {len(names) - 8} more" if len(names) > 8 else ""
            note = f"`{p}` has {n_lines} lines. It defines {shown}{more}."
        else:
            note = f"`{p}` has {n_lines} lines and defines no top-level function or class."
        nxt = files[k + 1] if k + 1 < len(files) else None
        yield "[assistant]\n" + note + (f" Next I will read `{nxt}`." if nxt else " I read every file.") + "\n\n"
        if names and k % 5 == 4:
            name = names[0]
            rows = grep_rows(files, texts, name)
            yield (f"[tool_call] grep {json.dumps({'pattern': name, 'path': DOC_DIRS[doc_i][0]})}\n[tool_result]\n"
                   + "\n".join(rows) + "\n[/tool_result]\n\n")
            yield (f"[assistant]\n`{name}` appears in {len(rows)} place(s) in the rows above. "
                   f"I will keep it in mind for the summary.\n\n")
        if k % 12 == 11:
            yield "[user]\n" + FOLLOW_UPS[(k // 12 + doc_i) % len(FOLLOW_UPS)] + "\n\n"


def build_doc(doc_i, src, short_rev, tok, specials, target, specials_ids):
    files = list_files(src, DOC_DIRS[doc_i])
    if not files:
        raise SystemExit(f"doc {doc_i}: no files under {DOC_DIRS[doc_i]} in {src}")
    texts = {}
    for p in files:
        with open(os.path.join(src, p), encoding="utf-8", errors="replace") as f:
            texts[p] = neutralize(f.read().replace("\r\n", "\n"), specials)
    parts, est, need = [], 0, target * 3.6 + 20_000  # characters; checked by tokenizing below
    for seg in transcript(doc_i, files, texts, short_rev, head=(doc_i == len(DOC_DIRS) - 1)):
        parts.append(seg)
        est += len(seg)
        if est > need:
            n = len(tok.encode("".join(parts), add_special_tokens=False).ids)
            if n >= target:
                break
            need = est + (target - n) * 4 + 20_000
    text = "".join(parts)
    ids = tok.encode(text, add_special_tokens=False).ids
    if len(ids) < target:
        raise SystemExit(f"doc {doc_i}: only {len(ids)} tokens from {DOC_DIRS[doc_i]}, need {target}")
    bad = [i for i in ids[:target] if i in specials_ids]
    if bad:
        raise SystemExit(f"doc {doc_i}: special token ids in body: {bad[:5]}")
    n_files = sum(1 for p in files if f"read_file {json.dumps({'path': p})}" in text)
    return ids[:target], text, n_files


def main():
    ap = argparse.ArgumentParser(description="Build the public traffic-tokpool-v1 token pool.")
    ap.add_argument("--src", required=True, help="vLLM source tree at --src-rev")
    ap.add_argument("--src-rev", required=True, help="the commit of --src (recorded in the header)")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json of the Qwen3.8-27B tokenizer")
    ap.add_argument("--doc-tokens", default="agent-v1", help="'agent-v1' or a comma list of 8 token counts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from tokenizers import Tokenizer

    targets = list(T.AGENT_V1_DOC_TOKENS) if a.doc_tokens == "agent-v1" else [int(x) for x in a.doc_tokens.split(",")]
    if len(targets) != len(DOC_DIRS):
        raise SystemExit(f"--doc-tokens needs {len(DOC_DIRS)} values")
    if targets[-1] < 60_000 + 3072:
        raise SystemExit("the head document (last) needs at least 63072 tokens for the chat head")
    with open(a.tokenizer, "rb") as f:
        tok_bytes = f.read()
    tok = Tokenizer.from_str(tok_bytes.decode())
    added = json.loads(tok_bytes)["added_tokens"]
    specials = sorted({t["content"] for t in added if len(t["content"]) > 1}, key=lambda s: (-len(s), s))
    specials_ids = {t["id"] for t in added}
    short_rev = a.src_rev[:12]
    docs, rows, corpus = [], [], hashlib.sha256()
    for i, target in enumerate(targets):
        ids, text, n_files = build_doc(i, a.src, short_rev, tok, specials, target, specials_ids)
        corpus.update(text.encode())
        rows.append(ids)
        docs.append({"doc_id": f"public-agent-v1-d{i}", "tokens": len(ids), "source_dirs": DOC_DIRS[i],
                     "files_read": n_files})
        print(f"doc {i} {DOC_DIRS[i]}: {len(ids)} tokens, {n_files} files", file=sys.stderr)
    head = {
        "schema": "traffic-tokpool-v1", "corpus": "public-agent-v1",
        "corpus_note": "coding-agent style transcripts generated by bench/pool/build_pool.py from source files of "
                       "the pinned repository below; each document cut to an exact token count",
        "corpus_sha256": corpus.hexdigest(),
        "sources": [{"repo": SOURCE_REPO, "rev": a.src_rev, "license": SOURCE_LICENSE}],
        "tokenizer": TOKENIZER_ID, "tokenizer_sha256": hashlib.sha256(tok_bytes).hexdigest(),
        "head_doc": len(targets) - 1, "docs": docs,
        "vocab_max_id": max(max(r) for r in rows),
    }
    tmp = a.out + ".tmp"
    with open(tmp, "wb") as raw:
        with lzma.open(raw, "wb", format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64, preset=6) as f:
            f.write((json.dumps(head) + "\n").encode())
            for r in rows:
                f.write((json.dumps(r) + "\n").encode())
    os.replace(tmp, a.out)
    with open(a.out, "rb") as f:
        print(json.dumps({"pool": os.path.basename(a.out), "sha256": hashlib.sha256(f.read()).hexdigest(),
                          "docs": [d["tokens"] for d in docs]}))


if __name__ == "__main__":
    main()
