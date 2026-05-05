<div align="center">
 
#  FOVIS
### FOveated VISion for Ultra-High-Resolution Remote Sensing Reasoning

</div>

## Introduction
 
Ultra-high-resolution remote sensing reasoning poses a distinctive challenge for foundation models: critical evidence is often small, sparse, and spatially distributed across a broad visual field. Answering such questions requires not only locating task-relevant regions, but also integrating them according to the intent of the question. Existing approaches typically rely on early token pruning or post-hoc test-time refinement, which either makes irreversible decisions before reasoning or introduces external search procedures during inference.
 
In this work, we present **FOVIS**, a new framework that enables *native selective computation* for ultra-high-resolution remote sensing imagery. Inspired by human foveal vision, **FOVIS** introduces **Foveated Attention**, which organizes visual tokens into 2D spatial chunks and focuses computation on a small set of task-relevant ones. At its core, **Foveal Routing** combines *affinity-based scoring* for query–chunk relevance estimation with *intent-guided scoring* to steer attention toward regions emphasized by the question. This gives the model an intrinsic mechanism to couple visual evidence grounding with reasoning.
 
To better evaluate this capability, we introduce **R³-VQA**, a reasoning-oriented visual question answering benchmark for ultra-high-resolution remote sensing, comprising 2K samples across 5 reasoning types. Built on Qwen3-VL-8B, **FOVIS** achieves state-of-the-art performance on three widely used UHR remote sensing benchmarks as well as **R³-VQA**, and surpasses the strongest baseline by 10.9% on average, while maintaining competitive inference efficiency.

## Installation
 
```bash
conda create -n fovis python=3.10
conda activate fovis
 
pip install -r requirements.txt
```
## Quick Start
 
### Training
 
Fine-tune Qwen3-VL-2B with FOVIS attention and LoRA:
 
```bash
bash scripts/train_fovis.sh
```
 
To train with **Qwen3-VL-8B**, simply change `MODEL_PATH` and `OUTPUT_DIR`:
 
```bash
MODEL_PATH="Qwen/Qwen3-VL-8B-Instruct"
OUTPUT_DIR="./output/qwen3vl-fovis-8b"
```

### Evaluation
 
```bash
CUDA_VISIBLE_DEVICES=0 python eval_XLRS.py
```
 
Before running, configure the paths at the top of `eval_XLRS.py`:
 
```python
CHECKPOINT       = "/path/to/your/lora/checkpoint"
BASE_MODEL       = "Qwen/Qwen3-VL-2B-Instruct"   # or "Qwen/Qwen3-VL-8B-Instruct"
OUTPUT_JSON      = "/path/to/output/results.json"
USE_FOVIS        = True
FOVIS_CHUNK_SIZE = 512
FOVIS_TOPK       = 3
```

## License
 
This project is released under the [MIT License](LICENSE).
