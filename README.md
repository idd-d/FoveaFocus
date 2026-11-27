# FoveaFocus

FoveaFocus grounds a GUI instruction using a screenshot and a frozen vision-language model. This repository contains the fixed pipeline used for the **72.30% ScreenSpot-Pro result with Qwen3-VL-8B-Instruct**. UI-TARS-1.5-7B uses the same search, resampling, refinement and selection code with its own coordinate interface.

## Installation

Use Linux, Python 3.11, NVIDIA GPUs and a CUDA driver compatible with PyTorch 2.9.1. The reference environment uses vLLM 0.15.0, Transformers 4.57.6 and A40 GPUs. Contact-sheet labels use DejaVu Sans at `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf` (the `fonts-dejavu-core` package on Ubuntu).

```bash
git clone https://github.com/idd-d/FoveaFocus.git
cd FoveaFocus
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download a model directory containing the complete checkpoint and tokenizer. Download ScreenSpot-Pro with its `annotations/*.json` and `images/` directories, or OSWorld-G with `benchmark/OSWorld-G_refined.json` and `benchmark/images/`. OSWorld-G Refined scores its 510 clickable tasks using the released rectangles and polygons. [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · [UI-TARS-1.5-7B](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B) · [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) · [OSWorld-G](https://github.com/xlang-ai/OSWorld-G)

## Run from scratch

Set the paths to the downloaded data and checkpoints. Each command starts its own local model service, generates all eight initial predictions from the raw screenshot, completes every later stage, scores the final clicks and shuts down the services.

```bash
python run.py --backend qwen3 --gpus 0 \
  --dataset /path/to/ScreenSpot-Pro --model-dir /path/to/Qwen3-VL-8B-Instruct
python run.py --backend uitars --gpus 0 \
  --dataset /path/to/ScreenSpot-Pro --model-dir /path/to/UI-TARS-1.5-7B
```

For eight independent replicas, use `--gpus 0 1 2 3 4 5 6 7`. Tasks go to available replicas. A small end-to-end check can use `--limit 8 --out result/smoke-qwen`. Use a distinct output directory for a subset. To run OSWorld-G with either model, set `--benchmark osworld-g --dataset /path/to/OSWorld-G`.

The Python package and installed command are both named `foveafocus`. The commands `python run.py`, `python -m foveafocus` and `foveafocus` accept the same options.

Relative to the working directory, the default output directory is `result/<backend>/<benchmark>/`. A fresh output directory needs only the raw benchmark and model files. Repeating a command resumes compatible checkpoints within its own output directory. The input manifest contains the sample ID, screenshot path, dimensions, hash and original instruction. Scoring reads the target geometry after inference.

```bash
python run.py --backend qwen3 --status
python run.py --out result/smoke-qwen --status
```

On cold storage the launcher waits up to 900 seconds for model readiness. Set FOVEAFOCUS_STARTUP_TIMEOUT to change this loading timeout.

Raw model inputs and responses live under `direct8/`, `crop_zoom/` and `gated_refinement/`. The final hit count and per-task predictions are in `evaluation_only/summary.json` and `evaluation_only/per_case.csv`.

## Fixed method

1. Sample eight full-screen clicks with temperature 1 and seeds 3407–3414. Normalize each axis to 0–1000 and apply complete-linkage clustering with a distance threshold of 10.
2. For each cluster, warp the full screenshot around its centroid (strength 24, bandwidth 0.16, cap 8,388,608 pixels). Predict greedily and invert the coordinate mapping.
3. Center a window spanning 30% of the viewport width and height on each warped prediction. Shift the window inside the screen at boundaries, upsample it and predict again. A 15% local contact sheet with cursor-marked candidates supplies the fallback selection when needed.
4. Return the largest eligible cluster’s local prediction when the full-screen samples agree and the local click is stable. Otherwise refine valid branches with 40% and 16% windows from the original screen. A final contact sheet asks the model for one candidate ID and the program returns its saved coordinate.

The gate thresholds are 10 normalized units for maximum initial spread and 0.05 of the local window dimensions for the normalized displacement. Post-gate computation is capped at 16 model attempts and 64,000 visual tokens per task. Downstream decoding is greedy with seed 3407. All stages use top-p 0.8, top-k 20, presence penalty 1.5 and repetition penalty 1.0. Grounding has a 1,024-token output limit and candidate ID selection has a 512-token limit.

Qwen uses its normalized computer-use point format. UI-TARS produces a point in processor-image pixels; its adapter maps that point through the processor’s 28-pixel stride to the same coordinate convention. The final candidate selection uses the same ID interface for both backbones.

## Reproduction record

The reference Qwen run hit **1,143 of 1,581** ScreenSpot-Pro targets. It returned early on 920 tasks, completed the deeper path on 649, reached the call budget on 10, and used the empty-pool fallback on 2. Replaying the original model responses through the extracted geometry, gate and candidate decisions reproduced those coordinates and counts. Fresh inference samples the initial clicks, so a new run can differ from the recorded score.

The Qwen reference implementation corresponds to commit `8f9a234` in the original [Density-GUI-Grounding repository](https://github.com/idd-d/Density-GUI-Grounding/tree/8f9a234). The top-level runner here constructs every stage from the current run’s own outputs. The shared backend adapter supplies the UI-TARS prompt, pixel conversion and visual-token stride.

Run the CPU checks from the checkout:

```bash
python -m unittest discover -s tests
FOVEAFOCUS_BACKEND=uitars python -m unittest discover -s tests
```
