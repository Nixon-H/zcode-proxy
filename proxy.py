#!/usr/bin/env python3
"""OpenAI-compatible shim in front of Mistral, for zcode.

zcode speaks OpenAI chat-completions and sends reasoning knobs Mistral rejects
(thinking / output_config / enable_thinking / reasoning objects, seed, user,
top-level system, developer role, message.name, message.reasoning_content).
Mistral also answers with a content *array* (thinking + text chunks) instead of
an OpenAI string. This proxy sits in the middle and fixes both directions:

  request  : reasoning level -> Mistral reasoning_effort enum, drop the rest
  response : thinking chunks -> reasoning_content, text chunks -> content

Streaming is passed through incrementally (SSE rewritten chunk by chunk) and
the normalized bytes are cached on disk, so a repeat request replays instantly.

Listens on 127.0.0.1 only. Upstream key is read from zcode's provider config.
"""
import json, hashlib, os, threading, time, urllib.request, urllib.error
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "https://api.mistral.ai"
PROVIDER_CONFIG = Path.home() / ".zcode/v2/provider_config.json"
CACHE_DIR = Path.home() / "zcode-proxy/cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 512 * 1024 * 1024   # 512 MB cache ceiling
TTL = 7 * 86400                 # 7 days
PORT = int(os.environ.get("ZCODE_PROXY_PORT", "8766"))

# zcode's dotted aliases -> Mistral's real model IDs
MODEL_ALIASES = {
    "deepseek-v4.1-flash": "deepseek-v4-1-flash-1017",
    "deepseek-v4.1-pro": "deepseek-v4-1-pro-1017",
    "zai-glm-5.3": "zai-glm-5-3",
    "zai-glm-5.2": "zai-glm-5-2",
    "zai-glm-5.3-flash": "zai-glm-5-3-flash",
}

# zcode reasoning levels -> Mistral's reasoning_effort enum.
# Mistral accepts none/low/high/xhigh/max for deepseek-v4-1-flash-1017 and
# 400s on 'medium'/'minimal', so those fold into the nearest supported value.
EFFORT_MAP = {
    "disabled": "none", "off": "none", "none": "none", "false": "none",
    "enabled": "high", "on": "high", "true": "high", "auto": "high",
    "minimal": "low", "low": "low",
    "medium": "high", "high": "high",
    "xhigh": "xhigh", "max": "max",
}

# reasoning_effort values each Mistral-hosted model actually accepts. Mistral
# 400s on anything outside the per-model set, so requests are clamped to these.
MODEL_EFFORTS = {
    "deepseek-v4-1-flash-1017": ["none", "low", "high", "xhigh", "max"],
    "zai-glm-5-3": ["low", "high", "max"],
    "zai-glm-5-3-flash": ["low", "high", "max"],
    "zai-glm-5-2": ["none", "low", "medium", "high", "xhigh", "max"],
}
EFFORT_RANK = {"none": 0, "minimal": 1, "low": 2, "medium": 3,
               "high": 4, "xhigh": 5, "max": 6}

# Fields Mistral's schema actually accepts. Anything else is dropped, because
# Mistral answers 422 extra_forbidden for unknown keys.
ALLOWED_TOP = {
    "model", "messages", "temperature", "top_p", "max_tokens", "stream", "stop",
    "random_seed", "tools", "tool_choice", "response_format", "presence_penalty",
    "frequency_penalty", "n", "prediction", "parallel_tool_calls",
    "prompt_cache_key", "safe_prompt", "reasoning_effort", "stream_options",
    "metadata",
}
ALLOWED_MSG = {"role", "content", "tool_calls", "tool_call_id"}

# Prompt-cache accounting. Mistral bills cached prompt tokens at 10% of the
# normal input price, so the hit rate is the number worth watching.
STATS = {"requests": 0, "disk_hits": 0, "disk_misses": 0,
         "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
STATS_LOCK = threading.Lock()


def record_usage(usage, disk_hit, model=""):
    if not isinstance(usage, dict):
        return
    det = usage.get("prompt_tokens_details") or {}
    pt = usage.get("prompt_tokens") or 0
    ct = det.get("cached_tokens") or 0
    with STATS_LOCK:
        STATS["requests"] += 1
        STATS["disk_hits" if disk_hit else "disk_misses"] += 1
        STATS["prompt_tokens"] += pt
        STATS["cached_tokens"] += ct
        STATS["completion_tokens"] += usage.get("completion_tokens") or 0
    pct = (100.0 * ct / pt) if pt else 0.0
    print(f"{'DISK-HIT ' if disk_hit else 'UPSTREAM'} {model:22s} "
          f"prompt={pt:6d} cached={ct:6d} ({pct:5.1f}%)", flush=True)


def _mistral_key():
    # 1. Own key: ~/zcode-proxy/.env, loaded by the systemd unit's
    #    EnvironmentFile. Keeps the proxy independent of zcode's config.
    key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if key:
        return key
    # 2. Fall back to zcode's provider config.
    try:
        pr = json.load(open(PROVIDER_CONFIG))
        for r in pr["config"]["providerConfigRules"]["providerRules"]:
            c = r.get("config", {})
            if c.get("api", {}).get("baseUrl", "").startswith("https://api.mistral.ai"):
                return c["access"]["apiKey"]
    except Exception:
        pass
    import re
    try:
        m = re.search(r"mstrl_[A-Za-z0-9_-]+", PROVIDER_CONFIG.read_text())
    except OSError:
        return ""
    return m.group(0) if m else ""


def _effort(value):
    if not isinstance(value, str):
        return None
    return EFFORT_MAP.get(value.strip().lower())


def _clamp_effort(model, effort):
    """Fold an unsupported level onto the nearest one the model accepts."""
    supported = MODEL_EFFORTS.get(model)
    if not supported or effort in supported:
        return effort
    want = EFFORT_RANK.get(effort, 4)
    # On a tie prefer the higher level: asking for more effort should not
    # silently land on less.
    return min(supported, key=lambda s: (abs(EFFORT_RANK.get(s, 4) - want),
                                         -EFFORT_RANK.get(s, 4)))


def _prefix_key(model, messages, tools):
    """Stable prompt_cache_key for the shared prefix (system prompt + tools).

    Mistral's cache is keyed on the prompt prefix, and an explicit key lifts
    the hit rate from ~0-55% (implicit) to ~90-95%. Deriving it from the prefix
    itself means every turn of every conversation that shares that prefix lands
    on the same cache entry, which is exactly the affinity the docs describe.
    """
    parts = []
    for m in messages:
        if m.get("role") != "system":
            break
        parts.append(str(m.get("content", "")))
    parts.append(json.dumps(tools or [], sort_keys=True))
    digest = hashlib.sha256(
        (model + "\x00" + "\x00".join(parts)).encode()
    ).hexdigest()[:16]
    return "zcp-" + digest


def _clean_messages(msgs):
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        nm = {"role": role}
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if not isinstance(p, dict):
                    continue
                if p.get("type") == "image_url":
                    iu = p.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else iu
                    if url:
                        parts.append({"type": "image_url", "image_url": url})
                elif p.get("type") == "text":
                    parts.append({"type": "text", "text": p.get("text", "")})
            nm["content"] = parts
        elif content is not None:
            nm["content"] = content
        if m.get("tool_calls"):
            nm["tool_calls"] = m["tool_calls"]
        if m.get("tool_call_id"):
            nm["tool_call_id"] = m["tool_call_id"]
        out.append(nm)
    return out


def translate_request(obj):
    """zcode/OpenAI body -> body Mistral accepts."""
    src = dict(obj)

    # 1. Collect the reasoning intent from every dialect zcode may emit.
    effort = _effort(src.get("reasoning_effort"))
    if effort is None:
        r = src.get("reasoning")
        if isinstance(r, dict):
            effort = _effort(r.get("effort"))
        elif isinstance(r, str):
            effort = _effort(r)
    if effort is None:
        oc = src.get("output_config")
        if isinstance(oc, dict):
            effort = _effort(oc.get("effort"))
    if effort is None:
        th = src.get("thinking")
        if isinstance(th, dict):
            t = str(th.get("type", "")).lower()
            if t in ("disabled", "none", "off"):
                effort = "none"
            elif t in ("enabled", "adaptive", "on"):
                effort = "high"
        elif isinstance(th, bool):
            effort = "high" if th else "none"
    if effort is None and "enable_thinking" in src:
        effort = "high" if src.get("enable_thinking") else "none"

    body = {k: v for k, v in src.items() if k in ALLOWED_TOP}

    # 2. Model alias + reasoning effort.
    body["model"] = MODEL_ALIASES.get(src.get("model", ""), src.get("model", ""))
    if effort:
        body["reasoning_effort"] = _clamp_effort(body["model"], effort)

    # 3. OpenAI-isms Mistral spells differently.
    if "seed" in src and "random_seed" not in body:
        body["random_seed"] = src["seed"]
    if "max_completion_tokens" in src and "max_tokens" not in body:
        body["max_tokens"] = src["max_completion_tokens"]
    if body.get("n") not in (None, 1):
        body["n"] = 1

    # 4. Top-level system prompt -> a system message.
    msgs = _clean_messages(src.get("messages") or [])
    sys_prompt = src.get("system")
    if sys_prompt:
        if isinstance(sys_prompt, list):
            text = "\n\n".join(
                p.get("text", "") for p in sys_prompt
                if isinstance(p, dict) and p.get("type") == "text"
            )
        else:
            text = str(sys_prompt)
        if text.strip():
            msgs.insert(0, {"role": "system", "content": text})
    body["messages"] = msgs

    # 5. Tool schemas: keep only what Mistral validates. Sorted by name so the
    # prefix stays byte-identical even if zcode reorders its tool list -- tool
    # order is part of the cached prefix, and reordering costs cache hits.
    if isinstance(body.get("tools"), list):
        tools = []
        for t in body["tools"]:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") or {}
            tools.append({"type": "function", "function": {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
            }})
        tools.sort(key=lambda t: t["function"]["name"])
        body["tools"] = tools
        if not tools:
            body.pop("tools", None)
            body.pop("tool_choice", None)

    # 6. tool_choice: zcode sends the OpenAI object form, Mistral wants a
    # bare string for auto/none/required and the object only for a named tool.
    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        kind = tc.get("type")
        if kind in ("auto", "none", "required", "any"):
            body["tool_choice"] = "required" if kind == "any" else kind
        elif kind == "function" and isinstance(tc.get("function"), dict):
            body["tool_choice"] = {"type": "function",
                                   "function": {"name": tc["function"].get("name", "")}}
        else:
            body.pop("tool_choice", None)

    # 7. Prompt-cache affinity. zcode sends no key, and Mistral's implicit
    # caching is unreliable, so derive a stable one from the shared prefix.
    if not body.get("prompt_cache_key"):
        body["prompt_cache_key"] = _prefix_key(
            body["model"], body["messages"], body.get("tools"))

    return body


def _split_content(content):
    """Mistral content array -> (text, reasoning)."""
    if isinstance(content, str):
        return content, ""
    if not isinstance(content, list):
        return "", ""
    text, reasoning = [], []
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "thinking":
            inner = part.get("thinking")
            if isinstance(inner, list):
                for c in inner:
                    if isinstance(c, dict) and c.get("type") == "text":
                        reasoning.append(c.get("text", ""))
                    elif isinstance(c, str):
                        reasoning.append(c)
            elif isinstance(inner, str):
                reasoning.append(inner)
        elif ptype == "text":
            text.append(part.get("text", ""))
    return "".join(text), "".join(reasoning)


def normalize_completion(obj):
    """Mistral chat.completion -> OpenAI chat.completion."""
    for choice in obj.get("choices") or []:
        choice.pop("response_error", None)
        msg = choice.get("message")
        if isinstance(msg, dict):
            text, reasoning = _split_content(msg.get("content"))
            msg["content"] = text
            if reasoning:
                msg["reasoning_content"] = reasoning
            if msg.get("tool_calls") is None:
                msg.pop("tool_calls", None)
    return obj


def normalize_chunk(obj):
    """Mistral chat.completion.chunk -> OpenAI chunk."""
    for choice in obj.get("choices") or []:
        choice.pop("response_error", None)
        delta = choice.get("delta")
        if isinstance(delta, dict):
            text, reasoning = _split_content(delta.get("content"))
            if text:
                delta["content"] = text
            else:
                delta.pop("content", None)
            if reasoning:
                delta["reasoning_content"] = reasoning
    return obj


def normalize_sse_line(line):
    """Rewrite one upstream SSE line into OpenAI-shaped SSE, or None to skip."""
    if not line:
        return None
    stripped = line.strip()
    if not stripped:
        return None
    if not stripped.startswith(b"data:"):
        return stripped + b"\n\n"
    payload = stripped[5:].strip()
    if payload == b"[DONE]":
        return b"data: [DONE]\n\n"
    try:
        obj = json.loads(payload)
    except Exception:
        return b"data: " + payload + b"\n\n"
    return b"data: " + json.dumps(normalize_chunk(obj)).encode() + b"\n\n"


def cache_key(path, body):
    return hashlib.sha256(path.encode() + b"\x00" + body).hexdigest()


def usage_from_sse(data):
    """Pull the usage object out of a normalized SSE blob."""
    for line in data.split(b"\n"):
        if not line.startswith(b"data: "):
            continue
        try:
            obj = json.loads(line[6:])
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("usage"):
            return obj["usage"]
    return None


def cache_get(key):
    f = CACHE_DIR / f"{key}.json"
    if f.exists() and (time.time() - f.stat().st_mtime) < TTL:
        return f.read_bytes()
    return None


def cache_put(key, data):
    try:
        (CACHE_DIR / f"{key}.json").write_bytes(data)
        total = sum(p.stat().st_size for p in CACHE_DIR.glob("*.json"))
        if total > MAX_BYTES:  # LRU evict oldest until under ceiling
            for p in sorted(CACHE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime):
                try:
                    size = p.stat().st_size
                    p.unlink()
                except OSError:
                    continue
                total -= size
                if total <= MAX_BYTES:
                    break
    except Exception:
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    # ---- helpers -------------------------------------------------------
    def _send(self, code, data, ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _chunk_write(self, data):
        self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

    def _chunk_end(self):
        self.wfile.write(b"0\r\n\r\n")

    def _upstream(self, path, body=None, method="POST"):
        headers = {"Authorization": "Bearer " + _mistral_key(),
                   "Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(UPSTREAM + path, data=body, method=method,
                                     headers=headers)
        # A single upstream stall used to abort the caller's whole run: the
        # handler raised, the client saw a truncated SSE stream, and the agent
        # died mid-task. Retry the transient classes (timeout, reset, 5xx) and
        # let the permanent ones through unchanged.
        last = None
        for attempt in range(3):
            try:
                return urllib.request.urlopen(req, timeout=600)
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == 2:
                    raise
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if attempt == 2:
                    raise
                last = e
            time.sleep(2 * (attempt + 1))
        raise last

    # ---- routes --------------------------------------------------------
    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            models = [{"id": a, "object": "model", "owned_by": "mistral"}
                      for a in MODEL_ALIASES]
            models += [{"id": m, "object": "model", "owned_by": "mistral"}
                       for m in MODEL_ALIASES.values()]
            return self._send(200, json.dumps({"object": "list", "data": models}).encode())
        if self.path.rstrip("/") in ("/health", "/"):
            return self._send(200, b'{"status":"ok"}')
        if self.path.rstrip("/") == "/stats":
            with STATS_LOCK:
                s = dict(STATS)
            pt = s["prompt_tokens"] or 1
            s["prompt_cache_read_pct"] = round(100.0 * s["cached_tokens"] / pt, 1)
            s["disk_cache_hit_pct"] = round(
                100.0 * s["disk_hits"] / (s["requests"] or 1), 1)
            s["cache_dir_bytes"] = sum(
                p.stat().st_size for p in CACHE_DIR.glob("*.json"))
            return self._send(200, json.dumps(s, indent=2).encode())
        try:
            resp = self._upstream(self.path, method="GET")
        except urllib.error.HTTPError as e:
            return self._send(e.code, e.read())
        except Exception as e:
            return self._send(502, str(e).encode())
        self._send(resp.status, resp.read())

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            src = json.loads(raw)
        except Exception:
            return self._send(400, b'{"error":"invalid json"}')

        body_obj = translate_request(src)
        body = json.dumps(body_obj).encode()
        key = cache_key(self.path, body)

        cached = cache_get(key)
        if cached is not None:
            if body_obj.get("stream"):
                record_usage(usage_from_sse(cached), True, body_obj.get("model", ""))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("X-Proxy-Cache", "hit")
                self.end_headers()
                self._chunk_write(cached)
                self._chunk_end()
            else:
                try:
                    record_usage(json.loads(cached).get("usage"), True, body_obj.get("model", ""))
                except Exception:
                    pass
                self._send(200, cached, extra={"X-Proxy-Cache": "hit"})
            return

        try:
            resp = self._upstream(self.path, body=body)
        except urllib.error.HTTPError as e:
            return self._send(e.code, e.read(), extra={"X-Proxy-Cache": "miss"})
        except Exception as e:
            return self._send(502, json.dumps({"error": str(e)}).encode())

        if body_obj.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Proxy-Cache", "miss")
            self.end_headers()
            acc = bytearray()
            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    out = normalize_sse_line(line)
                    if not out:
                        continue
                    acc += out
                    self._chunk_write(out)
                self._chunk_end()
            except Exception:
                try:
                    self._chunk_end()
                except Exception:
                    pass
            if acc:
                cache_put(key, bytes(acc))
                record_usage(usage_from_sse(bytes(acc)), False, body_obj.get("model", ""))
            return

        data = resp.read()
        if resp.status < 300:
            try:
                obj = normalize_completion(json.loads(data))
                data = json.dumps(obj).encode()
                record_usage(obj.get("usage"), False, body_obj.get("model", ""))
            except Exception:
                pass
            cache_put(key, data)
        self._send(resp.status, data, extra={"X-Proxy-Cache": "miss"})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
