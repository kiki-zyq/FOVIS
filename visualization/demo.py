"""Save the mean attention map of the selected question tokens."""

# Input
IMAGE_PATH = "demo.jpg"
QUESTION = "How many red tennis courts are there in the bottom right corner of the picture?"
OPTIONS = ["(A) 2", "(B) 5", "(C) 4", "(D) 3"]
LAYER_INDICES = [16]  # Zero-based language decoder indices.
QUERIES = [
    {"name": "red", "text": "red", "occurrence": 1},
    {"name": "tennis", "text": "tennis", "occurrence": 1},
    {"name": "courts", "text": "courts", "occurrence": 1},
]

# Inference
CHUNK_SIZE = 256
TOPK = 3
INTENT_ALPHA = 0.3
MAX_PIXELS = 4096 * 4096
MIN_PIXELS = 1024
MAX_NEW_TOKENS = 512
SEED = 42
DEVICE = "cuda:0"
CPU_THREADS = 4

# Output
OUTPUT_DIR = "attn_map"
COLORMAP = "jet"
OVERLAY_ALPHA = 0.42
SMOOTH_SIGMA_TOKENS = 1.2
UPPER_PERCENTILE = 99.5
PREVIEW_MAX_EDGE = 1800

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
sys.dont_write_bytecode = True


def relative_path(value, root=PROJECT_DIR):
    path = Path(value)
    if path.is_absolute() or path.drive:
        raise ValueError(f"Configure paths relative to {root}")
    return root / path


def settings(args):
    image = relative_path(IMAGE_PATH)
    output = relative_path(args.output or OUTPUT_DIR)
    inference = dict(model=args.model, checkpoint=args.checkpoint, dense=False,
        chunk_size=CHUNK_SIZE, topk=TOPK, intent_alpha=INTENT_ALPHA,
        device=DEVICE, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS,
        max_new_tokens=MAX_NEW_TOKENS, seed=SEED, local_files_only=args.local_files_only)
    if not image.is_file():
        raise FileNotFoundError(image)
    request = dict(question=QUESTION, options=OPTIONS, layer_indices=LAYER_INDICES,
        queries=QUERIES, inference=inference)
    render = dict(colormap=COLORMAP,
        alpha=OVERLAY_ALPHA, sigma=SMOOTH_SIGMA_TOKENS,
        upper_percentile=UPPER_PERCENTILE, preview_max_edge=PREVIEW_MAX_EDGE)
    return image, output, request, render


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct",
        help="Hugging Face model ID or local base-model directory")
    parser.add_argument("--checkpoint", required=True, help="Local FOVIS LoRA checkpoint directory")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", help="Output directory relative to this script")
    return parser.parse_args(argv)


def main():
    image, output, request, render = settings(parse_args())
    missing = [name for name in ["numpy", "PIL", "scipy", "matplotlib"] if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Install dependencies from the repository root: python -m pip install -r requirements.txt")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "fovis-attention-matplotlib"))
    from capture_engine import capture
    from render_maps import render_mean
    captured = capture(REPO_DIR, image, request, CPU_THREADS)
    for path in render_mean(image, output, captured, render):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
