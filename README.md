# tongflow-api-openrouter-free

Official [TongFlow](https://github.com/tong-io/tongflow) plugin. Routes text generation through [OpenRouter](https://openrouter.ai)'s **free** models — the default `gen-text` provider that ships with TongFlow.

## Capabilities

Implements these ABI slots (runs locally as a Python process, no GPU):

- **Generate / rewrite text** (`gen-text`) — create or edit copy from a prompt.
- **Split long text** (`split-text`) — break a long passage into chunks.
- **Arrange & batch groups** (`arrange-group`) — group and arrange text/clip batches for downstream processing.
- **Filter or drop clips** (`drop-video`) — drop unwanted clips by rule.

## Credentials

Add in TongFlow **Settings** (gear icon, top-right):

| Key | Required | Notes |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | ✅ | Create one at [openrouter.ai/keys](https://openrouter.ai/keys). Free models still need a key. |
| `OPENROUTER_FREE_MODEL` | optional | Override the default free model (e.g. `meta-llama/llama-3.3-70b-instruct:free`). |
| `OPENROUTER_HTTP_REFERER` | optional | Sent as the `HTTP-Referer` header for OpenRouter attribution. |
| `OPENROUTER_APP_TITLE` | optional | Sent as the `X-Title` header for OpenRouter attribution. |

Values are stored locally and take effect without a restart.
