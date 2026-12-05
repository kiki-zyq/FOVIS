from pathlib import Path
from .config import FOVISConfig


def add_model_arguments(parser):
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--checkpoint", help="Local FOVIS LoRA checkpoint directory")
    parser.add_argument("--dense", action="store_true", help="Use the native base model")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--topk", type=int, default=3, help="Includes the local chunk")
    parser.add_argument("--intent-alpha", type=float, default=0.3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-pixels", type=int, default=4096 ** 2)
    parser.add_argument("--min-pixels", type=int, default=32 ** 2)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")


def load_model(args):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not args.dense and not args.checkpoint:
        raise ValueError("FOVIS inference requires --checkpoint; use --dense for the base model")
    if args.dense and args.checkpoint:
        raise ValueError("--dense and --checkpoint are mutually exclusive")
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("FOVIS requires an NVIDIA CUDA device and FlashAttention 2")
    if args.min_pixels <= 0 or args.max_pixels < args.min_pixels or args.max_new_tokens <= 0:
        raise ValueError("Invalid pixel/token budget")
    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)
    processor.image_processor.size = {"shortest_edge": args.min_pixels, "longest_edge": args.max_pixels}
    processor.image_processor.min_pixels = args.min_pixels
    processor.image_processor.max_pixels = args.max_pixels
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device,
        attn_implementation="flash_attention_2", local_files_only=args.local_files_only).eval()
    finish = None
    if not args.dense:
        from .loading import load_fovis
        model, _, finish = load_fovis(model, args.checkpoint,
            FOVISConfig(args.chunk_size, args.topk, args.intent_alpha))
    cfg = model.generation_config
    cfg.do_sample = False
    cfg.temperature = cfg.top_p = cfg.top_k = None
    return model, processor, finish


def question_prompt(question, options=None, multi_select=False):
    if not options:
        return question
    suffix = ("This is a MULTIPLE-CHOICE question - you may select more than one answer.\n"
              "Please respond with all correct letters.\nThe answer is:" if multi_select else
              "Select the answer for the multiple-choice question based on the image. "
              "Only respond with the letter corresponding to the correct answer.\nThe answer is:")
    return question + "\nThe choices are listed below:\n" + "\n".join(options) + "\n" + suffix


def predict(model, processor, image_path, prompt, max_new_tokens=512):
    import torch
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(Path(image_path)) as source:
        image = source.convert("RGB")
    try:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        ids = output[0, inputs.input_ids.shape[1]:].detach().cpu().tolist()
        return {"answer": processor.decode(ids, skip_special_tokens=True),
                "generated_token_ids": ids, "new_tokens": len(ids),
                "image_grid_thw": inputs.image_grid_thw.tolist(),
                "truncated_at_max_new_tokens": len(ids) >= max_new_tokens}
    finally:
        image.close()
