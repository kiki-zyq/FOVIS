<p align="center">
  <img src="assets/logo.png" width="64" height="64" alt="FOVIS logo">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.svg">
    <img src="assets/wordmark-light.svg" width="136" height="64" alt="FOVIS">
  </picture>
</p>

<h3 align="center">FOveated VISion for Ultra-High-Resolution Remote Sensing Reasoning</h3>

<p align="center">
  <a href="https://kiki-zyq.github.io/fovis-project-page/"><img src="assets/badge-webpage.svg" alt="Webpage: FOVIS" height="24"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2612.13625"><img src="assets/badge-arxiv.svg" alt="arXiv: 2612.13625" height="24"></a>
  &nbsp;
  <a href="https://huggingface.co/kiki041126/fovis"><img src="assets/badge-model.svg" alt="Model: FOVIS on Hugging Face" height="24"></a>
  &nbsp;
  <a href="#visualization"><img src="assets/badge-visualize.svg" alt="Visualize: Demo" height="24"></a>
  &nbsp;
  <a href="LICENSE"><img src="assets/badge-license.svg" alt="License: MIT" height="24"></a>
  &nbsp;
  <a href="#citation"><img src="assets/badge-citation.svg" alt="Citation: BibTeX" height="24"></a>
</p>

## Abstract

Ultra-high-resolution remote sensing reasoning poses a distinctive challenge for foundation models: critical evidence is often small, sparse, and spatially distributed across a broad visual field. Answering such questions requires not only locating task-relevant regions, but also integrating them according to the intent of the question. Existing approaches typically rely on early token pruning or post-hoc test-time refinement, which either makes irreversible decisions before reasoning or introduces external search procedures during inference.

In this work, we present **FOVIS**, a new framework that enables *native selective computation* for ultra-high-resolution remote sensing imagery. Inspired by human foveal vision, **FOVIS** introduces **Foveated Attention**, which organizes visual tokens into 2D spatial chunks and focuses computation on a small set of task-relevant ones. At its core, **Foveal Routing** combines *affinity-based scoring* for query–chunk relevance estimation with *intent-guided scoring* to steer attention toward regions emphasized by the question. This gives the model an intrinsic mechanism to couple visual evidence grounding with reasoning.

To better evaluate this capability, we introduce **R³-VQA**, a reasoning-oriented visual question answering benchmark for ultra-high-resolution remote sensing, comprising 2K samples across 5 reasoning types. Built on Qwen3-VL-8B, FOVIS achieves state-of-the-art performance on three widely used UHR remote sensing benchmarks as well as R³-VQA, improving the average accuracy across these four benchmarks by 18.7% relative to its base model while maintaining competitive inference efficiency.

## Method

![FOVIS architecture](assets/architecture.png)

FOVIS uses affinity-based and intent-guided scoring to select relevant spatial chunks, then applies Foveated Attention to the current and selected chunks.

## Installation

```bash
conda create -n fovis python=3.10
conda activate fovis

pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Quick Start

### Training

Fine-tune Qwen3-VL-2B with FOVIS attention and LoRA:

```bash
cp scripts/datasets.example.json scripts/datasets.json

MODEL_PATH="Qwen/Qwen3-VL-2B-Instruct" \
OUTPUT_DIR="./output/qwen3vl-fovis-2b" \
bash scripts/train_fovis.sh
```

### Evaluation

Before running, configure the paths and parameters in the command below:

```bash
python eval_XLRS.py \
  --model "Qwen/Qwen3-VL-2B-Instruct" \
  --checkpoint "/path/to/your/lora/checkpoint" \
  --manifest "/path/to/xlrs.jsonl" \
  --output "/path/to/output/results.jsonl" \
  --chunk-size 256 \
  --topk 3 \
  --intent-alpha 0.3
```

## Visualization

Visualize the mean attention of selected question tokens with the same FOVIS implementation used for inference.

Set `IMAGE_PATH`, `QUESTION`, `OPTIONS`, `LAYER_INDICES`, and `QUERIES` at the top of `visualization/demo.py`, then specify the base model and its matching FOVIS LoRA checkpoint as in evaluation:

```bash
python visualization/demo.py \
  --model "Qwen/Qwen3-VL-8B-Instruct" \
  --checkpoint "/path/to/your/lora/checkpoint"
```

The default example selects `red`, `tennis`, and `courts` at decoder layer index `16` (zero-based).

**Question:** How many red tennis courts are there in the bottom right corner of the picture?

**Options:** (A) 2 · (B) 5 · (C) 4 · (D) 3

**FOVIS:** (A) 2

| Mean attention | Zoomed-in view |
| :---: | :---: |
| ![Mean attention for red tennis courts](visualization/attn_map/L16_phrase_mean.png) | ![Zoomed-in mean attention around the tennis courts](assets/demo_attention_zoom.png) |

Demo image: XLRS-Bench-lite, sample 809 (MiniFrance).

## License

This project is released under the [MIT License](LICENSE).

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{FOVIS,
  title={{FOVIS: FOveated VISion for Ultra-High-Resolution Remote Sensing Reasoning}},
  author={Zhou, Yunqi and Jiang, Chengjie and Zheng, Haowen and Wang, Xitian
          and Xu, Shouzheng and Long, Zexing and Shi, Letian and Fan, Xiaofeng
          and Yan, Jiafeng and Zhao, Sihang and Yuan, Chun and Li, Jing},
  journal={arXiv preprint arXiv:2612.13625},
  year={2026},
  url={https://arxiv.org/abs/2612.13625}
}
```
