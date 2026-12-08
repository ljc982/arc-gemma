# API

The dashboard and API listen on the same port (default `8080`).  The engine
listens on `8099` and is proxied by the control plane.

## OpenAI

### Chat completions

```http
POST /v1/chat/completions
Content-Type: application/json

{
  "model": "gemma-4-26b-a4b",
  "messages": [
    {"role": "system", "content": "You are a terse assistant."},
    {"role": "user", "content": "Explain MoE inference."}
  ],
  "stream": true,
  "temperature": 0.7,
  "max_tokens": 512
}
```

Streaming uses standard SSE (`data: {...}` lines, terminated by `data: [DONE]`).
The final chunks include llama.cpp `timings` when the engine provides them.

`chat_template_kwargs` and `reasoning_effort` are passed through to the engine's
chat template.  The dashboard sends `thinking: true|false` so the Gemma 4
thought channel can be toggled.

### Completions

```http
POST /v1/completions
{"prompt": "The capital of France is", "max_tokens": 32, "temperature": 0}
```

### Models

```http
GET /v1/models
```

## Anthropic

```http
POST /v1/messages
Content-Type: application/json

{
  "model": "gemma-4-26b-a4b",
  "max_tokens": 256,
  "system": "Be concise.",
  "messages": [{"role": "user", "content": "Hello"}],
  "stream": false
}
```

The proxy translates text messages to the OpenAI chat shape and returns an
Anthropic `message` object.  Streaming emits `message_start`,
`content_block_start`, `content_block_delta`, `content_block_stop`,
`message_delta`, and `message_stop` events.  Tool use is not translated yet.

## Telemetry

### `GET /api/status`

Engine state, command, plan, model summary, GPU, MTP path and uptime.

### `GET /api/stats`

A parsed view of:

- `llamacpp:predicted_tokens_seconds` → `decode_tps`
- `llamacpp:prompt_tokens_seconds` → `prefill_tps`
- `llamacpp:spec_decode_num_draft_tokens_total`
- `llamacpp:spec_decode_num_accepted_tokens_total`
- `llamacpp:spec_decode_num_drafts_total`
- `llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="i"}`
- `/slots` → per-slot state
- Windows `GPU Adapter Memory` → dedicated/shared MiB

Example:

```json
{
  "online": true,
  "decode_tps": 127.6,
  "prefill_tps": 1859.4,
  "draft_n": 183,
  "draft_accepted": 113,
  "draft_accept": 0.617,
  "mean_accepted_len": 2.83,
  "per_pos": [0.78, 0.66, 0.57, 0.49],
  "vram": {"dedicated_mib": 8210, "shared_mib": 0, "budget_mib": 9885},
  "slots": [{"id": 0, "is_processing": true, "n_ctx": 8192}],
  "history": [{"t": 1796723000, "decode_tps": 126.2}]
}
```

### `GET /api/xray`

Layer count, expert count, residency verdict, pack categories and byte types.
The dashboard builds the 30 × 128 map from this.

### `GET /metrics`

Proxied engine Prometheus text plus the dashboard's own counters.  Use this for
Grafana or a Prometheus scrape.

## Errors

The proxy returns the engine's status code and body when the engine is up.  When
the engine is down it returns `502` with:

```json
{"error": {"message": "engine unavailable: ...", "type": "engine_error"}}
```
