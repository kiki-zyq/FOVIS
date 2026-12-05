import os
import logging
import pathlib
import torch
import transformers
import sys
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))



from transformers import (
    Qwen3VLForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer

from fovis import register_fovis, patch_qwen3vl_model, FOVISConfig
from transformers.trainer_utils import get_last_checkpoint
local_rank = None


def rank0_print(*args):
    if local_rank in (-1, 0):
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.model.language_model.named_parameters():
            p.requires_grad = True
        model.lm_head.weight.requires_grad = True
    else:
        for n, p in model.model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.weight.requires_grad = False


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if model_args.use_fovis and model_args.fovis_alpha != 0.0:
        raise ValueError(
            "Intent pooling currently includes all non-visual text. During teacher-forced "
            "SFT this includes target answers. Use --fovis_alpha 0 for training; "
            "nonzero-alpha training requires a separately validated prompt-only mask."
        )

    local_rank = training_args.local_rank
    if not data_args.dataset_config:
        raise ValueError("--dataset_config is required; see scripts/datasets.example.json")
    os.makedirs(training_args.output_dir, exist_ok=True)
    attn_implementation = "flash_attention_2"
    if model_args.use_fovis:
        rank0_print("\n" + "="*70)
        rank0_print("  FOVIS Configuration")
        rank0_print("="*70)
        rank0_print(f"[FOVIS] Enabling FOVIS attention")
        rank0_print(f"[FOVIS] chunk_size={model_args.fovis_chunk_size}")
        rank0_print(f"[FOVIS] topk={model_args.fovis_topk}")
        rank0_print("="*70 + "\n")

        register_fovis(
            FOVISConfig(
                fovis_chunk_size=model_args.fovis_chunk_size,
                fovis_topk=model_args.fovis_topk,
                intent_alpha=model_args.fovis_alpha
            ),
            model_type="qwen3vl"
        )
        

    rank0_print(f"Loading model: {model_args.model_name_or_path}")
    rank0_print(f"Attention implementation: {attn_implementation}")

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        attn_implementation="flash_attention_2",
        torch_dtype=(torch.bfloat16 if training_args.bf16 else torch.float16),
    )
    data_args.model_type = "qwen3vl"

    rank0_print(f'Initialized model: {model_args.model_name_or_path}')
    rank0_print(f'Model class: {model.__class__.__name__}')

    if model_args.use_fovis:
        rank0_print("\n[FOVIS] Patching Qwen3-VL model...")
        patch_qwen3vl_model(model)

    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)

    if data_args.data_flatten or data_args.data_packing:
        raise ValueError("This release uses unpacked image SFT; set data_flatten=False and data_packing=False")

    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        rank0_print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    else:
        set_model(model_args, model)


    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        **data_module
    )

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)

    if last_checkpoint:
        logging.info(f"Resuming from checkpoint: {last_checkpoint}")
        trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        trainer.train()

    trainer.save_state()
    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train()
