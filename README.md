# TelemetryHUD

A local, real-time dashboard for exploring what happens while a transformer
language model generates text. TelemetryHUD runs a Hugging Face model on your
machine, streams its response to the browser, and visualizes token
probabilities, KV-cache growth, layer activations, sampled weight pathways, and
per-token latency.

The default model is
[`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
No hosted inference API is required.

## Features

- Streaming, multi-turn chat over WebSockets
- Live activation magnitudes for every transformer block
- WebGL2 visualization of sampled activation and weight pathways
- KV-cache usage, context length, and per-token latency
- Top-five next-token probabilities
- Interactive temperature and repetition-penalty controls
- Automatic acceleration with CUDA, Apple Metal (MPS), or CPU fallback
- Configurable Hugging Face model and context-window limit

## Requirements

- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/) (recommended)
- A modern browser with WebGL2 support
- Enough memory for the selected model
- Internet access on the first run to download model files and load Tailwind
  CSS from its CDN

GPU acceleration is optional. CPU inference works, but generation and initial
model loading will be slower.

## Quick start

Clone the repository, install the locked dependencies, and start the server:

```bash
git clone <repository-url>
cd TelemetryHUD
uv sync
uv run python main.py
```

Then open [http://localhost:8765](http://localhost:8765).

The first launch downloads the default model from Hugging Face, so it can take
longer than subsequent launches. Downloaded model files are stored in the
standard Hugging Face cache.

### Without uv

You can also use a regular virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install .
python main.py
```

## Configuration

TelemetryHUD reads these environment variables at startup:

| Variable | Default | Description |
| --- | --- | --- |
| `TELEMETRY_MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face model ID or local model path |
| `TELEMETRY_MAX_CONTEXT_TOKENS` | `8192` | Maximum context capacity, capped by the model's own limit |

For example:

```bash
TELEMETRY_MODEL_ID=Qwen/Qwen2.5-3B-Instruct \
TELEMETRY_MAX_CONTEXT_TOKENS=4096 \
uv run python main.py
```

Alternative models must expose a Transformers-style causal language model with
`model.layers`, attention output projections, and an `lm_head`. Architectures
with different internal names may require small changes to the telemetry hooks.

The server listens on all interfaces at port `8765`. To change the host or port,
edit the `uvicorn.run(...)` call at the bottom of `main.py`.

## How it works

The FastAPI backend loads the tokenizer and model once at startup. For each
prompt it:

1. Formats and trims the conversation to fit the configured context window.
2. Registers temporary forward hooks on the transformer blocks and language
   modeling head.
3. Runs generation in a background thread.
4. Streams generated text and telemetry packets to the browser over `/ws`.
5. Removes the hooks after generation completes.

The frontend is plain HTML and JavaScript. Canvas and WebGL2 render the KV-cache
and pathway views, while Tailwind's browser build provides the interface
styling.

### Endpoints

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Dashboard |
| `WS /ws` | Prompt, generated-token, and telemetry stream |
| `GET /ActivationPathWayAllLayers` | Latest layer and sampled-channel activations |
| `GET /WeightPathwayTopology` | Cached sampled attention-output topology |

## Project structure

```text
.
├── main.py                  # Model runtime, telemetry hooks, and FastAPI app
├── frontend/
│   ├── main.html            # Dashboard markup
│   └── assets/index.js      # WebSocket client and visualizations
├── pyproject.toml           # Project metadata and dependencies
└── uv.lock                  # Reproducible dependency lockfile
```

## Troubleshooting

**Startup appears to hang**

The model may still be downloading or moving to the GPU. Check the terminal for
`Loading ...` and `Transferring model ...` messages.

**Out-of-memory error**

Use a smaller model, reduce `TELEMETRY_MAX_CONTEXT_TOKENS`, or allow the app to
run on a machine with more CPU/GPU memory.

**Dashboard loads without styling**

The frontend loads Tailwind CSS from jsDelivr. Check the browser's network
access or replace the CDN script with a locally built stylesheet.

**Activation graph does not render**

Confirm that WebGL2 and hardware acceleration are enabled in the browser.

## Development

Run the application directly while editing:

```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8765 --reload
```

Reload mode imports the application again when files change, which also reloads
the model. For model-heavy development, running `uv run python main.py` and
restarting only when backend code changes is usually faster.
