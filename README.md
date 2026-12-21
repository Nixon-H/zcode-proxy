# zcode-proxy

Local OpenAI-compatible proxy in front of Mistral, used by **zcode** as a provider.
Listens on `127.0.0.1:8766` only.

## Why it exists

zcode speaks OpenAI chat-completions and sends reasoning knobs Mistral rejects
(`thinking`, `output_config`, `enable_thinking`, `reasoning`, `seed`, `user`,
top-level `system`, `developer` role, `message.name`, `message.reasoning_content`,
`tool_choice: {"type":"auto"}`). Mistral also answers with `content` as an array
of `thinking` + `text` chunks instead of an OpenAI string. The proxy fixes both
directions.

## What it does

- **Reasoning levels** — maps zcode's levels onto Mistral's `reasoning_effort`
  enum (`disabled`→`none`, `enabled`→`high`, `medium`→`high`, `minimal`→`low`)
  and clamps to what each model actually accepts, so no combination 400s.
- **Response shaping** — `thinking` chunks become `reasoning_content`, `text`
  chunks become a plain `content` string, in both streaming and non-streaming.
- **Prompt-cache affinity** — injects a stable `prompt_cache_key` derived from
  the shared prefix (system prompt + tools). Mistral bills cached prompt tokens
  at 10% of the input price; an explicit key lifts the hit rate from ~0-55%
  (implicit) to ~85-90%.
- **Prefix stability** — sorts tool definitions by name so the cached prefix
  stays byte-identical even if the client reorders them.
- **Disk cache** — normalized responses keyed by sha256 of the translated
  request, 512 MB LRU ceiling, 7-day TTL, only 2xx cached.

## Control

```bash
m              # usage
m-start        # start
m-stop         # stop
m-restart      # restart
m-status       # systemd status
m-logs         # follow journal
m-stats        # prompt-cache + disk-cache hit rates
m-cache        # cache size and entry count
m-models       # models exposed
m-test         # one real request through the proxy
```

Backed by the `zcode-proxy` systemd user unit (`Restart=always`, enabled at
login). Aliases live at the end of `~/.zshrc`.


## Development

The proxy is stdlib-only. Run the offline unit tests with:

```bash
python3 -m unittest discover -s tests -v
```

The tests cover request translation, response/SSE normalization, cache expiry,
and LRU eviction. They do not call Mistral or require an API key.

## Models

| Alias | Mistral ID | Context | Reasoning levels |
|---|---|---|---|
| `deepseek-v4.1-flash` | `deepseek-v4-1-flash-1017` | 1,048,576 | none, low, high, xhigh, max |
| `zai-glm-5.3` | `zai-glm-5-3` | 1,048,576 | low, high, max |
| `zai-glm-5.3-flash` | `zai-glm-5-3-flash` | 1,048,576 | low, high, max |
| `zai-glm-5.2` | `zai-glm-5-2` | 1,048,576 | none, low, medium, high, xhigh, max |

`zai-glm-5-3` and `zai-glm-5-3-flash` cannot disable reasoning — Mistral only
accepts `low`/`high`/`max` for them, so `disabled` clamps to `low`.

## Notes

- The Mistral API key lives in `~/zcode-proxy/.env` (mode `600`), loaded by the
  systemd unit's `EnvironmentFile`. The proxy reads `MISTRAL_API_KEY` from the
  environment first and only falls back to `~/.zcode/v2/provider_config.json`,
  so it keeps working if zcode rewrites or drops its provider config.
- zcode's provider entry is `local-deepseek` in that same file, pointing at
  `http://127.0.0.1:8766/v1`.
- Streaming is passed through incrementally; the normalized bytes are cached
  as they go, so a repeat request replays instantly.
- If this ever moves off a single-user box, put a token check in front of it.
