import json
import asyncio
import math
import os
import queue
import time
from threading import Thread
from pathlib import Path

# Avoid multiprocessing loader workers (and their semaphore resources) on macOS.
os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "false")

import torch
import torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer
import uvicorn
def _find_device():
    if torch.accelerator.is_available(): return  torch.accelerator.current_accelerator().type 
    else: return "cpu"
app = FastAPI(title="TelemetryHub", docs_url=None, redoc_url=None)

MODEL_ID = os.getenv("TELEMETRY_MODEL_ID", "Qwen/Qwen3.5-0.8B")
device = _find_device()
model_dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
print(f"Loading {MODEL_ID} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if device == "mps":
    model = AutoModelForCausalLM.from_pretrained( MODEL_ID, dtype=model_dtype, low_cpu_mem_usage=True)
    print("Transferring model to mps...")
    model = model.to(device)
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=model_dtype,
        device_map=device,
        low_cpu_mem_usage=True,
    )
model.eval()

def get_decoder_layers(model):
    for path in [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "text_model", "layers"),
        ("model", "layers"),
        ("text_model", "layers"),
        ("layers",),
    ]:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")
layers = get_decoder_layers(model)
text_config = model.config.get_text_config()
layer_names = [f"model.layers.{index}" for index, _ in enumerate(layers)]
print(layer_names)
latest_activation_path = [0.0] * len(layer_names)
SAMPLED_CHANNEL_COUNT = min(48, text_config.hidden_size)
CHANNEL_INDICES = (
    torch.linspace(0, text_config.hidden_size - 1, SAMPLED_CHANNEL_COUNT)
    .round()
    .to(torch.long)
    .tolist()
)
latest_channel_activations = [
    [0.0] * SAMPLED_CHANNEL_COUNT for _ in layers
]
weight_topology_cache = None
MAX_NEW_TOKENS = 192
MAX_CONTEXT_TOKENS = min(
    int(getattr(text_config, "max_position_embeddings", 32768)),
    int(os.getenv("TELEMETRY_MAX_CONTEXT_TOKENS", "8192")),
)
KV_HEAD_COUNT = int(
    getattr(text_config, "num_key_value_heads", text_config.num_attention_heads)
)
KV_HEAD_DIM = int(
    getattr(
        text_config,
        "head_dim",
        text_config.hidden_size // text_config.num_attention_heads,
    )
)
KV_BYTES_PER_TOKEN = (
    text_config.num_hidden_layers
    * KV_HEAD_COUNT
    * KV_HEAD_DIM
    * 2  # keys + values
    * torch.empty((), dtype=model_dtype).element_size()
)


def prepare_chat_inputs(messages):
    """Fit complete recent turns into the configured context window."""
    prompt_budget = MAX_CONTEXT_TOKENS - MAX_NEW_TOKENS
    while True:
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if inputs["input_ids"].shape[1] <= prompt_budget or len(messages) <= 2:
            return inputs.to(device)
        # Keep the system prompt and discard the oldest complete user/assistant turn.
        del messages[1:3]


def activation_path_payload(
    activations,
    channel_activations=None,
    token=None,
    token_id=None,
    sequence_length=0,
):
    """Serialize layer magnitudes and sampled hidden-feature activity."""
    max_activation = max(activations, default=0.0) or 1.0
    normalized = [round(value / max_activation, 4) for value in activations]
    channel_activations = channel_activations or latest_channel_activations
    return {
        "type": "ActivationPathWayAllLayers",
        "token": token,
        "token_id": token_id,
        "sequence_length": sequence_length,
        "created_at_ms": round(time.time() * 1000),
        "layers": [
            {
                "index": index,
                "name": layer_names[index],
                "activation": round(float(raw_value), 4),
                "normalized_activation": normalized[index],
                "channels": [
                    {
                        "slot": slot,
                        "feature_index": CHANNEL_INDICES[slot],
                        "activation": round(float(channel_value), 4),
                    }
                    for slot, channel_value in enumerate(channel_activations[index])
                ],
            }
            for index, raw_value in enumerate(activations)
        ],
    }


def weight_pathway_topology():
    """Sample strong attention-output weights into a browser-sized topology."""
    global weight_topology_cache
    if weight_topology_cache is not None:
        return weight_topology_cache

    nodes = [
        {
            "id": f"L{layer_index}:C{channel_slot}",
            "layer": layer_index,
            "channel": channel_slot,
            "feature_index": feature_index,
        }
        for layer_index in range(len(layers))
        for channel_slot, feature_index in enumerate(CHANNEL_INDICES)
    ]
    output_layer_index = len(layers)
    nodes.append({
        "id": "OUTPUT",
        "layer": output_layer_index,
        "channel": 0,
        "feature_index": None,
        "kind": "output",
    })
    edges = []
    edges_per_channel = min(10, SAMPLED_CHANNEL_COUNT)

    with torch.no_grad():
        for layer_index in range(1, len(layers)):
            layer = layers[layer_index]
            attention = getattr(layer, "self_attn", None)
            linear_attention = getattr(layer, "linear_attn", None)
            projection = (
                getattr(attention, "o_proj", None)
                or getattr(linear_attention, "out_proj", None)
                or getattr(getattr(layer, "mlp", None), "down_proj", None)
            )
            if projection is None:
                continue
            weight = projection.weight
            target_indices = torch.linspace(
                0, weight.shape[0] - 1, SAMPLED_CHANNEL_COUNT, device=weight.device
            ).round().to(torch.long)
            source_indices = torch.linspace(
                0, weight.shape[1] - 1, SAMPLED_CHANNEL_COUNT, device=weight.device
            ).round().to(torch.long)
            sampled = (
                weight.index_select(0, target_indices)
                .index_select(1, source_indices)
                .detach()
                .abs()
                .float()
                .cpu()
            )
            layer_max = float(sampled.max().item()) or 1.0
            strengths, source_slots = torch.topk(
                sampled, k=edges_per_channel, dim=1
            )
            for target_slot in range(SAMPLED_CHANNEL_COUNT):
                for strength, source_slot in zip(
                    strengths[target_slot], source_slots[target_slot]
                ):
                    edges.append({
                        "source": f"L{layer_index - 1}:C{int(source_slot)}",
                        "target": f"L{layer_index}:C{target_slot}",
                        "strength": round(float(strength) / layer_max, 4),
                    })

        output_indices = torch.tensor(CHANNEL_INDICES, device=model.lm_head.weight.device)
        output_strengths = (
            model.lm_head.weight
            .index_select(1, output_indices)
            .detach()
            .abs()
            .float()
            .mean(dim=0)
            .cpu()
        )
        output_max = float(output_strengths.max().item()) or 1.0
        for source_slot, strength in enumerate(output_strengths):
            edges.append({
                "source": f"L{len(layers) - 1}:C{source_slot}",
                "target": "OUTPUT",
                "strength": round(float(strength) / output_max, 4),
            })

    weight_topology_cache = {
        "type": "WeightPathwayTopology",
        "sampled_channels_per_layer": SAMPLED_CHANNEL_COUNT,
        "hidden_size": text_config.hidden_size,
        "output_layer_index": output_layer_index,
        "total_model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "nodes": nodes,
        "edges": edges,
    }
    return weight_topology_cache


@app.get("/ActivationPathWayAllLayers")
async def all_layer_activations():
    """Return the latest activation magnitude for every transformer block."""
    return activation_path_payload(list(latest_activation_path))


@app.get("/WeightPathwayTopology")
async def weight_pathways():
    return await asyncio.to_thread(weight_pathway_topology)


@app.get("/")
async def hud():
    return FileResponse(Path(__file__).parent / "frontend" / "main.html")


# --- CUSTOM TELEMETRY STREAMER ---
class TelemetryStreamer(BaseStreamer):
    """Emit one telemetry event and activation snapshot per generated token."""

    def __init__(self, tokenizer, event_queue, snapshot_provider):
        self.queue = event_queue
        self.tokenizer = tokenizer
        self.snapshot_provider = snapshot_provider
        self.next_tokens_are_prompt = True

    def put(self, value):
        if self.next_tokens_are_prompt:
            self.next_tokens_are_prompt = False
            return
        for value_item in value.reshape(-1):
            token_id = int(value_item.item())
            self.queue.put({
                "type": "token",
                "token": self.tokenizer.decode(
                    [token_id],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                ),
                "token_id": token_id,
                "token_count": 1,
                "activation_snapshot": self.snapshot_provider(),
            })

    def end(self):
        self.queue.put({"type": "end"})


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("⚡ Frontend HUD Connected")
    messages = [
        {
            "role": "system",
            "content": (
                "You are a concise, accurate English-language assistant. "
                "Answer the user's actual question directly. Do not translate "
                "or switch languages unless the user asks you to."
            ),
        }
    ]

    try:
        while True:
            raw_data = await websocket.receive_text()
            payload = json.loads(raw_data)
            prompt = payload.get("prompt", "")

            if not prompt:
                continue

            messages.append({"role": "user", "content": prompt})
            inputs = prepare_chat_inputs(messages)

            # Thread-safe queue for telemetry data packets
            event_queue = queue.Queue()
            # One aggregate activation magnitude for every transformer block.
            layer_activations = [0.0] * len(layers)
            channel_activations = [
                [0.0] * SAMPLED_CHANNEL_COUNT for _ in layers
            ]
            last_logits = None
            hooks = []

            def capture_activation_snapshot():
                return {
                    "layers": list(layer_activations),
                    "channels": [list(layer) for layer in channel_activations],
                }

            streamer = TelemetryStreamer(
                tokenizer, event_queue, capture_activation_snapshot
            )

            # 1. Forward Hook for Transformer Layers
            def make_layer_hook(layer_idx):
                def hook_fn(module, input, output):
                    tensor = output[0] if isinstance(output, tuple) else output
                    # Mean L2-norm across sequence and feature dimensions
                    norm_val = float(tensor.norm(dim=-1).mean().item())
                    layer_activations[layer_idx] = norm_val
                    latest_activation_path[layer_idx] = norm_val
                    sampled = tensor[0, -1, CHANNEL_INDICES].detach().abs().float()
                    sampled_max = float(sampled.max().item()) or 1.0
                    normalized_channels = [
                        round(float(value) / sampled_max, 4)
                        for value in sampled.cpu()
                    ]
                    channel_activations[layer_idx] = normalized_channels
                    latest_channel_activations[layer_idx] = normalized_channels
                return hook_fn

            # 2. Forward Hook on LM Head for Top-K Logits
            def lm_head_hook(module, input, output):
                nonlocal last_logits
                # Grab latest logits tensor [batch, seq_len, vocab_size]
                logits = output[0, -1, :] if output.dim() == 3 else output[-1, :]
                last_logits = logits.detach()

            # Register Hooks
            for i, layer in enumerate(layers):
                hooks.append(layer.register_forward_hook(make_layer_hook(i)))
            hooks.append(model.lm_head.register_forward_hook(lm_head_hook))
            detailed_controls = payload.get("detailed_controls");

            # Run generation in background thread
            gen_thread = Thread(
                target=model.generate,
                kwargs=dict(
                    **inputs,
                    streamer=streamer,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=float(
                        detailed_controls.get("temperature",0.6)
                    ),
                    top_p=0.8,
                    top_k=20,
                    repetition_penalty=float(
                        detailed_controls.get("repetition_penalty",0.9)
                    ),
                    no_repeat_ngram_size=4,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
            )
            gen_thread.start()

            seq_len = inputs["input_ids"].shape[1]
            assistant_chunks = []
            last_token_at = time.perf_counter()

            # Stream packets in real time as generation progresses
            while True:
                # Non-blocking pull from queue
                try:
                    item = event_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.005) # 5ms loop polling
                    continue

                if item.get("type") == "end":
                    break

                if item.get("type") == "token":
                    emitted_token_count = item.get("token_count", 1)
                    now = time.perf_counter()
                    latency_ms = (now - last_token_at) * 1000 / max(1, emitted_token_count)
                    last_token_at = now
                    seq_len += emitted_token_count
                    token_text = item["token"]
                    assistant_chunks.append(token_text)

                    # Compute Top-K Token Probabilities
                    top_k_data = []
                    normalized_entropy = None
                    if last_logits is not None:
                        probs = F.softmax(last_logits / 0.7, dim=-1)
                        top_probs, top_indices = torch.topk(probs, k=5)
                        entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
                        normalized_entropy = float(
                            entropy.item() / math.log(probs.numel())
                        )
                        
                        for prob, idx in zip(top_probs, top_indices):
                            top_k_data.append({
                                "token": tokenizer.decode([idx.item()]),
                                "prob": round(float(prob.item()), 4)
                            })

                    kv_bytes = KV_BYTES_PER_TOKEN * seq_len

                    activation_snapshot = item.get("activation_snapshot") or {}
                    activation_path = activation_path_payload(
                        activation_snapshot.get("layers", list(layer_activations)),
                        channel_activations=activation_snapshot.get("channels") or [
                            list(layer) for layer in channel_activations
                        ],
                        token=token_text,
                        token_id=item["token_id"],
                        sequence_length=seq_len,
                    )

                    packet = {
                        "type": "generation_token",
                        "token": token_text,
                        "sequence_length": seq_len,
                        "kv_cache_bytes": kv_bytes,
                        "latency_ms": round(latency_ms, 2),
                        "entropy": "None",
                        "kv_cache": {
                            "bytes": kv_bytes,
                            "bytes_per_token": KV_BYTES_PER_TOKEN,
                            "tokens": seq_len,
                            "capacity_tokens": MAX_CONTEXT_TOKENS,
                            "layers": text_config.num_hidden_layers,
                            "kv_heads": KV_HEAD_COUNT,
                            "head_dim": KV_HEAD_DIM,
                        },
                        "activations": [
                            layer["normalized_activation"]
                            for layer in activation_path["layers"]
                        ],
                        "ActivationPathWayAllLayers": activation_path,
                        "top_k": top_k_data
                    }

                    await websocket.send_text(json.dumps(packet))

            assistant_text = "".join(assistant_chunks)
            if assistant_text:
                messages.append({"role": "assistant", "content": assistant_text})
            for h in hooks:
                h.remove()
    except WebSocketDisconnect:
        print(" Client disconnected")
app.mount("/", StaticFiles(directory=Path(__file__).parent / "frontend", html=True), name="frontend")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765)
