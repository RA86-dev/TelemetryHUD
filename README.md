# TelemetryHUD
A visualized version of the weights and neurons of a AI model.
## Features:
- WebGPU based graphs
    - Visualization of each neurons
- Temperature based customization (Temperature meaning creativity)
    - Repetition Penalty customization
## Installation
To install, you need the following requirements
- A computer with a either integrated or some sort of GPU from AMD or NVIDIA.
- `uv` (install [here](https://docs.astral.sh/uv/getting-started/installation/))

1. First, clone the repository.
```git clone https://github.com/RA86-dev/TelemetryHUD.git```
2. Then, run uv sync to automatically download all necessary packages.
```uv sync```
3. Run uv run to run the script, and watch it download the model and prepare the frontend.
```uv run main.py```
## ENVIRONMENT Parameters
- TELEMETRY_MODEL_ID - The model chosen. Currently, it supports Gemma 4 + Qwen3.5. Other architectures have not been tested. Default is Qwen3.5 0.8B.
