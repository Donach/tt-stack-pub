"""The router's tokenizer: the decode model's HF tokenizer and chat template, rendered the way vLLM renders them.

vLLM's chat endpoint renders ``messages`` (+ ``tools``, ``chat_template_kwargs``, ``add_generation_prompt``,
``continue_final_message``) with the model's chat template and encodes the text with ``add_special_tokens=False``;
the completions endpoint encodes a string prompt with the default special tokens (Qwen2Tokenizer adds none).
The router's ids must equal the RTX server's (prefix tracking keys on them): check with the RTX ``POST /tokenize``.
"""

from __future__ import annotations

import json
from pathlib import Path

# vLLM 0.32 renderers/chat_utils.py: TEXT_PART_TYPES and how each one's text is read (MM_PARSER_MAP)
_TEXT_KEY = {"text": "text", "input_text": "text", "output_text": "text", "refusal": "refusal", "thinking": "thinking"}
_SKIP_NONE = ("text", "refusal")  # PART_TYPES_TO_SKIP_NONE_CONTENT
_BILLING_HEADER = "x-anthropic-billing-header"  # _CLAUDE_CODE_BILLING_HEADER


class HFTokenizer:
    def __init__(self, path: str):
        from transformers import AutoTokenizer  # deferred: the unit tests use a fake tokenizer

        self.path = str(Path(path))
        self.tok = AutoTokenizer.from_pretrained(self.path, trust_remote_code=False)
        tpl = Path(self.path) / "chat_template.jinja"
        if not getattr(self.tok, "chat_template", None) and tpl.exists():
            self.tok.chat_template = tpl.read_text()

    @staticmethod
    def _messages(msgs: list, developer_role: bool = False) -> list:
        """``messages`` as vLLM 0.32 hands them to the chat template (renderers/chat_utils.parse_chat_messages with
        this template's detected content format "openai", then renderers/hf.safe_apply_chat_template). Rebuilt on a
        copy; the forwarded body is untouched. Mirrored, because each one changes the rendered text:

        - content: a string becomes one text part, None no parts; list parts are rebuilt as {"type": "text"} (text,
          input_text, output_text, refusal, thinking; a None text/refusal part is dropped); any other part (media)
          raises: vLLM expands media placeholders the router cannot reproduce.
        - system: a leading "x-anthropic-billing-header" line (Claude Code via a gateway) is stripped.
        - tool: text parts are joined with "\\n" into a string.
        - assistant: vLLM normalizes the legacy ``reasoning_content`` alias when ``reasoning`` is null or absent.
          The renderer then exposes the selected value as both fields.
          ``tool_calls[].function.arguments`` JSON strings are parsed (the template iterates ``arguments|items``);
          empty/None/invalid/non-object arguments become {} and an empty ``tool_calls`` list is dropped.
        - other fields are dropped except ``name``, ``task`` (strings) and ``tool_call_id``.
        - role "developer" (OpenAI / Codex-style clients): this template has no developer role and raises
          "Unexpected message role." (11-08: ~0.5% of production requests went to the RTX untokenized). vLLM turns
          every developer message into a system message and then, if any system message is not first or there are
          several, merges all system messages into ONE first system message (text parts joined "\\n", messages
          joined "\\n\\n", empty ones dropped)."""
        conv = [_vllm_message(m) for m in msgs]
        _postprocess(conv)
        if not developer_role and any(m["role"] == "developer" for m in conv):
            conv = _consolidate_system([dict({k: v for k, v in m.items() if k != "tools"}, role="system")
                                        if m["role"] == "developer" else m for m in conv])
        return conv

    def chat_ids(self, body: dict) -> list[int]:
        cont = bool(body.get("continue_final_message", False))
        kw = _template_kwargs(body, add_generation_prompt=bool(body.get("add_generation_prompt", not cont)),
                              continue_final_message=cont)
        text = self.tok.apply_chat_template(
            self._messages(body["messages"], _supports_developer(self.tok.chat_template)), tools=body.get("tools"),
            tokenize=False, **kw)
        return list(self.tok.encode(text, add_special_tokens=False))

    def text_ids(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=True))


def _template_kwargs(body: dict, **extra) -> dict:
    """chat_completion/protocol.build_chat_params: the request's ``reasoning_effort`` reaches the template (this
    one reads ``reasoning_effort`` and ``enable_thinking``) and, unless the client set ``enable_thinking`` in
    ``chat_template_kwargs``, sets enable_thinking = (effort != "none"). Request-level values override
    ``chat_template_kwargs`` (renderers/params.merge_kwargs: None and "auto" do not override)."""
    user = dict(body.get("chat_template_kwargs") or {})
    effort = body.get("reasoning_effort")
    extra["reasoning_effort"] = effort
    if effort is not None and "enable_thinking" not in user:
        extra["enable_thinking"] = effort != "none"
    return user | {k: v for k, v in extra.items() if v is not None and v != "auto"}


def _supports_developer(template) -> bool:
    """vLLM renderers/hf._detect_developer_role_support: the template names the role in quotes."""
    t = template if isinstance(template, str) else json.dumps(template)
    return '"developer"' in t or "'developer'" in t


def _vllm_message(m: dict) -> dict:
    """renderers/chat_utils._parse_chat_message_content for one text-only message, content format "openai"."""
    if not isinstance(m, dict):
        raise ValueError("message is not an object")
    role = m["role"]
    content = m.get("content")
    if content is None:
        parts = []
    elif isinstance(content, str):
        parts = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        parts = content
    else:
        raise ValueError(f"unsupported content type {type(content).__name__}")
    if role == "system":
        parts = _strip_billing_header(parts)
    out_parts = []
    for p in parts:
        if isinstance(p, str):
            out_parts.append({"type": "text", "text": p})
            continue
        typ = p.get("type") if isinstance(p, dict) else None
        if typ not in _TEXT_KEY:
            raise ValueError(f"non-text content part {typ!r}; the router does not render multimodal prompts")
        text = p.get(_TEXT_KEY[typ])
        if text is None and typ in _SKIP_NONE:
            continue
        if not isinstance(text, str):
            raise ValueError(f"content part {typ!r} without a string")
        out_parts.append({"type": "text", "text": text})
    out = {"role": role, "content": out_parts}
    if role == "assistant":
        if m.get("tool_calls") is not None:
            out["tool_calls"] = list(m["tool_calls"])
        reasoning = m.get("reasoning")
        if reasoning is None:
            reasoning = m.get("reasoning_content")
        if reasoning is not None:
            out["reasoning"] = out["reasoning_content"] = reasoning
    elif role == "tool":
        if "tool_call_id" in m:
            out["tool_call_id"] = m["tool_call_id"]
        out["content"] = "\n".join(p["text"] for p in out_parts)
    for k in ("name", "task"):
        if isinstance(m.get(k), str):
            out[k] = m[k]
    if role == "developer":
        out["tools"] = m.get("tools")
    return out


def _strip_billing_header(parts: list) -> list:
    """chat_utils._strip_claude_code_billing_header: drop the header line (its value changes every request)."""
    out = []
    for p in parts:
        if isinstance(p, str):
            text = p
        elif isinstance(p, dict) and p.get("type") == "text":
            text = p.get("text")
        else:
            text = None
        if not (isinstance(text, str) and text.startswith(_BILLING_HEADER)):
            out.append(p)
            continue
        rest = text.partition("\n")[2]
        if rest:
            out.append(rest if isinstance(p, str) else {**p, "text": rest})
    return out


def _postprocess(conv: list) -> None:
    """chat_utils._postprocess_messages on the rebuilt messages (tool calls copied before they are changed)."""
    for m in conv:
        if m["role"] != "assistant" or "tool_calls" not in m or not isinstance(m["tool_calls"], list):
            continue
        if not m["tool_calls"]:
            del m["tool_calls"]
            continue
        m["tool_calls"] = [_parse_args(t) for t in m["tool_calls"]]


def _parse_args(tc):
    """One tool call with its arguments as vLLM renders them: a dict stays, a JSON-object string is parsed, and
    anything else (None, "", invalid JSON, a non-object) becomes {}. A non-object entry or a non-function call
    raises, as vLLM refuses the request (400)."""
    if not isinstance(tc, dict):
        raise ValueError("assistant tool_calls entries must be objects")
    fn = tc.get("function")
    if tc.get("type", "function") != "function" or not isinstance(fn, dict):
        raise ValueError("chat completions only support assistant tool_calls of type 'function'")
    a = fn.get("arguments")
    if a:
        if isinstance(a, dict):
            parsed = a
        elif isinstance(a, str):
            try:
                parsed = json.loads(a)
            except json.JSONDecodeError:
                parsed = None
        else:
            parsed = a
        if not isinstance(parsed, dict):
            parsed = {}
    else:
        parsed = {}
    return dict(tc, function=dict(fn, arguments=parsed))


def _consolidate_system(conv: list) -> list:
    """renderers/hf._consolidate_system_messages."""
    texts, rest, needs = [], [], False
    for i, m in enumerate(conv):
        if m["role"] == "system":
            if i > 0 or texts:
                needs = True
            c = m.get("content", "")
            if isinstance(c, list):
                c = "\n".join(p["text"] if isinstance(p, dict) and "text" in p else p
                              for p in c if (isinstance(p, dict) and "text" in p) or isinstance(p, str))
            if c:
                texts.append(c)
        else:
            rest.append(m)
    if not needs:
        return conv
    return [{"role": "system", "content": "\n\n".join(texts)}, *rest]
