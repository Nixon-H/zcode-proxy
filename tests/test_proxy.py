import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import proxy


class TranslateRequestTests(unittest.TestCase):
    def test_openai_dialect_is_translated_for_mistral(self):
        src = {
            "model": "deepseek-v4.1-flash",
            "system": "system prompt",
            "messages": [
                {"role": "developer", "content": "dev instruction", "name": "drop-me"},
                {"role": "user", "content": "hello", "reasoning_content": "drop-me"},
            ],
            "thinking": {"type": "enabled"},
            "seed": 1234,
            "max_completion_tokens": 77,
            "user": "drop-me",
            "tools": [
                {"type": "function", "function": {"name": "zeta", "description": "z", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "alpha", "description": "a", "parameters": {"type": "object"}}},
            ],
            "tool_choice": {"type": "auto"},
        }

        out = proxy.translate_request(src)

        self.assertEqual(out["model"], "deepseek-v4-1-flash-1017")
        self.assertEqual(out["reasoning_effort"], "high")
        self.assertEqual(out["random_seed"], 1234)
        self.assertEqual(out["max_tokens"], 77)
        self.assertNotIn("user", out)
        self.assertEqual(out["messages"][0], {"role": "system", "content": "system prompt"})
        self.assertEqual(out["messages"][1], {"role": "system", "content": "dev instruction"})
        self.assertNotIn("name", out["messages"][1])
        self.assertEqual([t["function"]["name"] for t in out["tools"]], ["alpha", "zeta"])
        self.assertEqual(out["tool_choice"], "auto")
        self.assertTrue(out["prompt_cache_key"].startswith("zcp-"))

    def test_effort_clamps_to_model_supported_values(self):
        out = proxy.translate_request({
            "model": "zai-glm-5.3",
            "messages": [],
            "enable_thinking": False,
        })
        self.assertEqual(out["reasoning_effort"], "low")

    def test_tool_choice_any_maps_to_required(self):
        out = proxy.translate_request({
            "model": "deepseek-v4.1-flash",
            "messages": [],
            "tools": [{"type": "function", "function": {"name": "x"}}],
            "tool_choice": {"type": "any"},
        })
        self.assertEqual(out["tool_choice"], "required")

    def test_empty_tool_list_removes_tools_and_tool_choice(self):
        out = proxy.translate_request({
            "model": "deepseek-v4.1-flash",
            "messages": [],
            "tools": [],
            "tool_choice": "auto",
        })
        self.assertNotIn("tools", out)
        self.assertNotIn("tool_choice", out)


class NormalizeTests(unittest.TestCase):
    def test_completion_content_array_becomes_openai_shape(self):
        obj = {
            "choices": [{
                "message": {
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": "why"}]},
                        {"type": "text", "text": "answer"},
                    ],
                    "tool_calls": None,
                },
                "response_error": {"x": 1},
            }]
        }
        out = proxy.normalize_completion(obj)
        msg = out["choices"][0]["message"]
        self.assertEqual(msg["content"], "answer")
        self.assertEqual(msg["reasoning_content"], "why")
        self.assertNotIn("tool_calls", msg)
        self.assertNotIn("response_error", out["choices"][0])

    def test_sse_chunk_is_normalized(self):
        chunk = {
            "choices": [{
                "delta": {"content": [{"type": "text", "text": "partial"}]},
                "response_error": {"x": 1},
            }]
        }
        line = ("data: " + json.dumps(chunk) + "\r\n").encode()
        out = proxy.normalize_sse_line(line)
        self.assertIsNotNone(out)
        payload = json.loads(out[6:])
        self.assertEqual(payload["choices"][0]["delta"]["content"], "partial")
        self.assertNotIn("response_error", payload["choices"][0])

    def test_usage_from_sse_finds_usage_object(self):
        blob = b'data: {"choices":[]}\n\ndata: {"usage":{"prompt_tokens":10}}\n\ndata: [DONE]\n\n'
        self.assertEqual(proxy.usage_from_sse(blob), {"prompt_tokens": 10})


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache_dir = Path(self.tmp.name)
        self.patches = [
            mock.patch.object(proxy, "CACHE_DIR", self.cache_dir),
            mock.patch.object(proxy, "MAX_BYTES", 100),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_cache_round_trip_and_expiry(self):
        key = "abc"
        proxy.cache_put(key, b"small")
        self.assertEqual(proxy.cache_get(key), b"small")
        f = self.cache_dir / "abc.json"
        old = time.time() - proxy.TTL - 1
        os.utime(f, (old, old))
        self.assertIsNone(proxy.cache_get(key))

    def test_cache_lru_eviction_actually_reduces_total_size(self):
        for name, size, age in [("old", 60, 300), ("mid", 30, 200)]:
            p = self.cache_dir / f"{name}.json"
            p.write_bytes(b"x" * size)
            ts = time.time() - age
            os.utime(p, (ts, ts))

        proxy.cache_put("new", b"x" * 50)

        total = sum(p.stat().st_size for p in self.cache_dir.glob("*.json"))
        self.assertLessEqual(total, proxy.MAX_BYTES)
        self.assertFalse((self.cache_dir / "old.json").exists())
        self.assertTrue((self.cache_dir / "new.json").exists())


class KeyFallbackTests(unittest.TestCase):
    def test_missing_provider_config_returns_empty_key(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            with mock.patch.dict(os.environ, {"MISTRAL_API_KEY": ""}, clear=False), \
                 mock.patch.object(proxy, "PROVIDER_CONFIG", missing):
                self.assertEqual(proxy._mistral_key(), "")


if __name__ == "__main__":
    unittest.main()
