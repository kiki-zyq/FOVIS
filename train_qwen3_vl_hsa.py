#!/usr/bin/env python3
"""
Training script for Qwen3-VL-HSA
"""

import os
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Environment Setup
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"

import torch
import torch.nn as nn
from torch.utils.data import Dataset
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import transformers
from transformers import (
    AutoProcessor,
    TrainingArguments,
    Trainer,
    HfArgumentParser,
)
from transformers.trainer_utils import get_last_checkpoint

from qwen3_vl_hsa import Qwen3VLHSAForConditionalGeneration

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    """Arguments for model configuration."""
    model_name_or_path: str = field(
        default="Qwen/Qwen3-VL-2B-Instruct",
        metadata={"help": "Path to pretrained model"}
    )
    enable_hsa: bool = field(
        default=True,
        metadata={"help": "Enable HSA layers"}
    )
    chunk_spatial_size: int = field(
        default=8,
        metadata={"help": "Spatial size for visual chunks (e.g., 8x8 or 16x16)"}
    )
    chunk_topk: int = field(
        default=8,
        metadata={"help": "Number of chunks to retrieve per query token"}
    )
    hsa_layer_indices: List[int] = field(
        default_factory=lambda: [8, 16, 24],
        metadata={"help": "Layers to insert HSA (Qwen3-VL-2B has 28 layers)"}
    )
    prefer_triton: bool = field(
        default=False,
        metadata={"help": "Use Triton kernel for HSA (experimental)"}
    )
    enable_gumbel_noise: bool = field(
        default=True,
        metadata={"help": "Enable Gumbel noise for learnable top-k selection"}
    )
    enable_softmax: bool = field(
        default=False,
        metadata={"help": "Use softmax instead of softplus for weight normalization"}
    )


@dataclass
class DataArguments:
    """Arguments for data loading."""
    data_path: str = field(
        metadata={"help": "Path to training data JSON"}
    )
    image_folder: str = field(
        metadata={"help": "Path to image folder"}
    )
    max_length: int = field(
        default=8192,
        metadata={"help": "Maximum sequence length (tokens)"}
    )
    max_pixels: int = field(
        default=32 * 1024 * 1024,
        metadata={"help": "Maximum pixels per image"}
    )
    min_pixels: int = field(
        default=256 * 256,
        metadata={"help": "Minimum pixels (256x256)"}
    )
    validation_split: float = field(
        default=0.02,
        metadata={"help": "Fraction of data to use for validation (0.02 = 2%)"}
    )
    val_seed: int = field(
        default=42,
        metadata={"help": "Random seed for validation split"}
    )


@dataclass
class TrainingArguments(TrainingArguments):
    """Extended training arguments with freezing options and validation."""
    output_dir: str = field(default="./outputs/qwen3_vl_hsa")
    num_train_epochs: int = field(default=3)
    per_device_train_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=8)
    learning_rate: float = field(default=5e-5)
    weight_decay: float = field(default=0.01)
    warmup_ratio: float = field(default=0.1)
    lr_scheduler_type: str = field(default="cosine")

    # Logging and saving
    logging_steps: int = field(default=5)
    save_steps: int = field(default=100)
    save_total_limit: int = field(default=5)

    # Evaluation settings
    eval_strategy: str = field(default="steps")
    eval_steps: int = field(default=100)
    per_device_eval_batch_size: int = field(default=1)

    # Best model saving
    load_best_model_at_end: bool = field(default=True)
    metric_for_best_model: str = field(default="eval_loss")
    greater_is_better: bool = field(default=False)

    # Precision and optimization
    fp16: bool = field(default=False)
    bf16: bool = field(default=True)
    gradient_checkpointing: bool = field(default=True)
    max_grad_norm: float = field(default=1.0)
    adam_beta1: float = field(default=0.9)
    adam_beta2: float = field(default=0.98)

    # Data loading
    dataloader_num_workers: int = field(default=4)
    dataloader_pin_memory: bool = field(default=True)
    remove_unused_columns: bool = field(default=False)

    # Distributed training
    report_to: str = field(default="tensorboard")
    deepspeed: Optional[str] = field(default=None)
    ddp_find_unused_parameters: bool = field(default=False)
    ddp_backend: str = field(default="nccl")

    # Freezing options
    freeze_vision_tower: bool = field(
        default=True,
        metadata={"help": "Freeze vision encoder"}
    )
    freeze_language_model: bool = field(
        default=True,
        metadata={"help": "Freeze LLM base (keep HSA trainable)"}
    )
    freeze_lm_head: bool = field(
        default=True,
        metadata={"help": "Freeze output projection"}
    )
    train_hsa_only: bool = field(
        default=False,
        metadata={"help": "Only train HSA layers (most memory efficient)"}
    )


class Qwen3VLHSADataset(Dataset):
    """Dataset for Qwen3-VL-HSA with proper token handling."""

    def __init__(
        self,
        data_path: str,
        image_folder: str,
        processor: transformers.ProcessorMixin,
        max_length: int = 8192,
    ):
        super().__init__()
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.image_folder = Path(image_folder)
        self.ignore_index = -100

        # Dynamic token ID detection
        image_token_candidates = ["<|image_pad|>", "<image>"]
        self.image_token_id = None

        for token in image_token_candidates:
            if token in self.tokenizer.vocab:
                self.image_token_id = self.tokenizer.convert_tokens_to_ids(token)
                break
            elif hasattr(self.tokenizer, 'get_added_vocab') and token in self.tokenizer.get_added_vocab():
                self.image_token_id = self.tokenizer.convert_tokens_to_ids(token)
                break

        if self.image_token_id is None:
            self.image_token_id = 151655
            logger.warning(f"Using fallback image_token_id: {self.image_token_id}")

        # Get assistant header token sequence
        assistant_header_text = "<|im_start|>assistant"
        self.assistant_header_ids = self.tokenizer.encode(
            assistant_header_text,
            add_special_tokens=False
        )

        logger.info(f"Dataset config - image_token_id: {self.image_token_id}, "
                   f"assistant_header_ids: {self.assistant_header_ids}")

        # Load data
        logger.info(f"Loading data from {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        logger.info(f"Loaded {len(self.data)} samples")

        self._resolution_logged = False
        self._masking_logged = False

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # Load image
        image_path = self.image_folder / sample['image'][0]
        try:
            image = Image.open(image_path).convert('RGB')

            if not self._resolution_logged and idx < 3:
                w, h = image.size
                logger.info(f"[Sample {idx}] Image: {w}x{h} = {w*h:,} pixels")
                if idx == 2:
                    self._resolution_logged = True

        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            image = Image.new('RGB', (512, 512), color=(128, 128, 128))

        # Prepare conversation
        conversations = sample['conversations']
        messages = []

        for turn in conversations:
            role = "user" if turn['from'] == 'human' else "assistant"
            content = turn['value']

            if role == "user" and len(messages) == 0:
                content = content.replace("<image>\n", "").replace("\n<image>", "").strip()
                messages.append({
                    "role": role,
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": content}
                    ]
                })
            else:
                messages.append({"role": role, "content": content})

        # Apply chat template
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        # Process inputs
        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=False,
            truncation=False,
            max_length=self.max_length,
        )

        # Fix grid_thw dimension
        if 'image_grid_thw' in inputs:
            grid_thw = inputs['image_grid_thw']
            if grid_thw.dim() == 1:
                inputs['image_grid_thw'] = grid_thw.unsqueeze(0)
            elif grid_thw.dim() == 2 and grid_thw.shape[0] != 1:
                inputs['image_grid_thw'] = grid_thw[:1]

        # Create labels with proper masking
        input_ids = inputs['input_ids'].squeeze(0)
        labels = input_ids.clone()

        # Mask vision tokens
        vision_mask = (labels == self.image_token_id)
        num_vision_tokens = vision_mask.sum().item()
        labels[vision_mask] = self.ignore_index

        # Find assistant header and mask everything before it
        ids_list = input_ids.tolist()
        header_len = len(self.assistant_header_ids)
        assistant_start_idx = -1

        for i in range(len(ids_list) - header_len + 1):
            if ids_list[i:i+header_len] == self.assistant_header_ids:
                assistant_start_idx = i + header_len
                break

        if assistant_start_idx != -1:
            labels[:assistant_start_idx] = self.ignore_index
            masking_success = True
        else:
            logger.warning(f"[Sample {idx}] Assistant header not found, masking entire sequence")
            labels[:] = self.ignore_index
            masking_success = False

        # Diagnostic logging once
        if not self._masking_logged:
            num_total = len(labels)
            num_masked = (labels == self.ignore_index).sum().item()
            num_trainable = num_total - num_masked

            logger.info(f"Label masking - Total: {num_total}, Masked: {num_masked}, "
                       f"Trainable: {num_trainable} ({num_trainable/num_total:.1%})")

            if num_trainable == 0:
                logger.error("No trainable tokens! Loss will be 0")
            elif num_trainable < 10:
                logger.warning(f"Very few trainable tokens ({num_trainable})")

            self._masking_logged = True

        # Prepare output
        result = {
            'input_ids': input_ids,
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'pixel_values': inputs['pixel_values'].squeeze(0),
            'image_grid_thw': inputs['image_grid_thw'],
            'labels': labels,
        }

        return result


@dataclass
class DataCollatorForVisionLanguage:
    """Collate batch for vision-language training with proper padding."""

    processor: transformers.ProcessorMixin

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_ids = [f['input_ids'] for f in features]
        attention_mask = [f['attention_mask'] for f in features]
        labels = [f['labels'] for f in features]

        max_length = max(len(ids) for ids in input_ids)
        pad_token_id = self.processor.tokenizer.pad_token_id

        batch = {
            'input_ids': [],
            'attention_mask': [],
            'labels': [],
            'pixel_values': [],
            'image_grid_thw': [],
        }

        for f in features:
            pad_length = max_length - len(f['input_ids'])

            batch['input_ids'].append(
                torch.cat([
                    f['input_ids'],
                    torch.full((pad_length,), pad_token_id, dtype=torch.long)
                ])
            )

            batch['attention_mask'].append(
                torch.cat([
                    f['attention_mask'],
                    torch.zeros(pad_length, dtype=torch.long)
                ])
            )

            batch['labels'].append(
                torch.cat([
                    f['labels'],
                    torch.full((pad_length,), -100, dtype=torch.long)
                ])
            )

            batch['pixel_values'].append(f['pixel_values'])

            grid_thw = f['image_grid_thw']
            if grid_thw.dim() == 1:
                grid_thw = grid_thw.unsqueeze(0)
            batch['image_grid_thw'].append(grid_thw)

        batch['input_ids'] = torch.stack(batch['input_ids'])
        batch['attention_mask'] = torch.stack(batch['attention_mask'])
        batch['labels'] = torch.stack(batch['labels'])
        batch['pixel_values'] = torch.cat(batch['pixel_values'], dim=0)
        batch['image_grid_thw'] = torch.cat(batch['image_grid_thw'], dim=0)

        return batch


import gc

class MemoryEfficientTrainer(Trainer):
    """Trainer with memory optimization and processor saving. FIXED VERSION."""

    def __init__(self, *args, processor=None, **kwargs):
        """
        Initialize trainer with processor for checkpoint saving.

        Args:
            processor: AutoProcessor instance to save with checkpoints
        """
        super().__init__(*args, **kwargs)
        self._logged_batch_info = False
        self.processor = processor

    def training_step(self, model, inputs, *args, **kwargs):
        if not self._logged_batch_info:
            seq_len = inputs['input_ids'].shape[1]
            batch_size = inputs['input_ids'].shape[0]
            num_images = inputs['pixel_values'].shape[0]

            logger.info(f"Batch info - size: {batch_size}, seq_len: {seq_len}, images: {num_images}")

            if 'image_grid_thw' in inputs and inputs['image_grid_thw'].shape[0] > 0:
                t, h, w = inputs['image_grid_thw'][0].tolist()
                logger.info(f"Image grid - T={t}, H={h}, W={w}, visual_tokens={t*h*w}")

            self._logged_batch_info = True

        loss = super().training_step(model, inputs, *args, **kwargs)

        if self.state.global_step % self.args.gradient_accumulation_steps == 0:
            torch.cuda.empty_cache()
            gc.collect()

        return loss

    def _save_checkpoint(self, model, trial, metrics=None):
        """
        Save checkpoint with memory cleanup and processor.

        FIXED: Now saves processor to every checkpoint directory.
        """
        torch.cuda.empty_cache()
        gc.collect()

        try:
            super()._save_checkpoint(model, trial, metrics)
        except TypeError:
            super()._save_checkpoint(model, trial)

        if self.processor is not None:
            checkpoint_folder = os.path.join(
                self.args.output_dir,
                f"checkpoint-{self.state.global_step}"
            )
            try:
                self.processor.save_pretrained(checkpoint_folder)
                logger.info(f"✓ Processor saved to {checkpoint_folder}")
            except Exception as e:
                logger.warning(f"✗ Failed to save processor to {checkpoint_folder}: {e}")
        else:
            logger.warning("⚠ Processor is None, cannot save to checkpoint")

        torch.cuda.empty_cache()
        gc.collect()


def freeze_model_for_hsa_training(
    model: Qwen3VLHSAForConditionalGeneration,
    args: TrainingArguments,
):
    """Freeze model components while keeping HSA layers trainable."""
    logger.info("Configuring parameter freezing for HSA training")

    for param in model.parameters():
        param.requires_grad = True

    if args.freeze_vision_tower:
        logger.info("Freezing vision encoder...")
        visual = None

        if hasattr(model, 'visual'):
            visual = model.visual
        elif hasattr(model, 'model') and hasattr(model.model, 'visual'):
            visual = model.model.visual
        elif hasattr(model, '_base_model') and hasattr(model._base_model, 'model'):
            visual = model._base_model.model.visual

        if visual is not None:
            vision_params = 0
            for param in visual.parameters():
                param.requires_grad = False
                vision_params += param.numel()
            logger.info(f"Frozen vision encoder: {vision_params:,} params")
        else:
            logger.warning("Vision encoder not found")

    if args.freeze_language_model:
        logger.info("Freezing language model base...")

        lm = None
        if hasattr(model, 'language_model'):
            lm = model.language_model
        elif hasattr(model, 'model') and hasattr(model.model, 'language_model'):
            lm = model.model.language_model
        elif hasattr(model, '_base_model'):
            if hasattr(model._base_model, 'model'):
                lm = model._base_model.model.language_model
            elif hasattr(model._base_model, 'language_model'):
                lm = model._base_model.language_model

        if lm is not None:
            lm_params = 0
            for name, param in lm.named_parameters():
                if 'hsa' not in name.lower():
                    param.requires_grad = False
                    lm_params += param.numel()
            logger.info(f"Frozen LM base: {lm_params:,} params")
        else:
            logger.warning("Language model not found")

    if args.freeze_lm_head:
        logger.info("Freezing LM head...")
        lm_head = None

        if hasattr(model, 'lm_head'):
            lm_head = model.lm_head
        elif hasattr(model, '_base_model') and hasattr(model._base_model, 'lm_head'):
            lm_head = model._base_model.lm_head

        if lm_head is not None:
            head_params = 0
            for param in lm_head.parameters():
                param.requires_grad = False
                head_params += param.numel()
            logger.info(f"Frozen LM head: {head_params:,} params")
        else:
            logger.warning("LM head not found")

    logger.info("Ensuring HSA layers are trainable...")
    hsa_params = 0

    if hasattr(model, 'hsa_layers') and len(model.hsa_layers) > 0:
        for layer_idx, layer in model.hsa_layers.items():
            for param in layer.parameters():
                param.requires_grad = True
                hsa_params += param.numel()
        logger.info(f"HSA layers: {hsa_params:,} trainable params at indices {list(model.hsa_layers.keys())}")
    else:
        logger.warning("No HSA layers found")

    logger.info("Configuring ChunkMemoryGenerator...")
    chunk_gen_params = 0

    if hasattr(model, 'chunk_memory_generator') and model.chunk_memory_generator is not None:
        if args.train_hsa_only:
            for param in model.chunk_memory_generator.parameters():
                param.requires_grad = True
                chunk_gen_params += param.numel()
            logger.info(f"ChunkMemoryGenerator: {chunk_gen_params:,} trainable params")
        else:
            for param in model.chunk_memory_generator.parameters():
                param.requires_grad = True
                chunk_gen_params += param.numel()

            visual = (
                model.visual if hasattr(model, 'visual')
                else model.model.visual if hasattr(model, 'model') and hasattr(model.model, 'visual')
                else None
            )

            if visual is not None and hasattr(visual, 'merger'):
                merger_params = 0
                for param in visual.merger.parameters():
                    param.requires_grad = True
                    merger_params += param.numel()
                logger.info(f"Vision merger: {merger_params:,} trainable params")

            logger.info(f"ChunkMemoryGenerator: {chunk_gen_params:,} trainable params")
    else:
        logger.warning("ChunkMemoryGenerator not found")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"Parameter summary - Total: {total_params:,}, "
               f"Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%), "
               f"HSA: {hsa_params:,}, ChunkMemoryGenerator: {chunk_gen_params:,}")

    if trainable_params == 0:
        raise RuntimeError("No trainable parameters! Check freezing configuration")

    return model


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logger.setLevel(logging.INFO)
    logger.info("="*60)
    logger.info("Starting Qwen3-VL-HSA training (FIXED VERSION)")
    logger.info("="*60)
    logger.info(f"Model: {model_args.model_name_or_path}")
    logger.info(f"Data: {data_args.data_path}")
    logger.info(f"Output: {training_args.output_dir}")
    logger.info(f"HSA enabled: {model_args.enable_hsa}")
    logger.info(f"Validation split: {data_args.validation_split:.1%}")
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint:
            logger.info(f"✓ Found checkpoint: {last_checkpoint}")
            logger.info(f"  Will resume training from this checkpoint")
        else:
            logger.info(f"✓ Output directory exists but no checkpoint found")
            logger.info(f"  Starting fresh training")
    else:
        logger.info(f"✓ Creating new output directory: {training_args.output_dir}")

    logger.info(f"Loading processor from {model_args.model_name_or_path}")
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True
    )

    if hasattr(processor, 'image_processor'):
        processor.image_processor.max_pixels = data_args.max_pixels
        processor.image_processor.min_pixels = data_args.min_pixels

        max_res = int(data_args.max_pixels ** 0.5)
        logger.info(f"Configured max resolution: ~{max_res}x{max_res}")
    else:
        logger.error("processor.image_processor not found")
        raise ValueError("Image processor is required for vision-language training")

    is_distributed = training_args.local_rank != -1 or int(os.environ.get("WORLD_SIZE", 1)) > 1
    logger.info(f"Distributed training: {is_distributed}")
    if is_distributed:
        logger.info(f"Local rank: {training_args.local_rank}, World size: {os.environ.get('WORLD_SIZE', 1)}")

    logger.info("Loading Qwen3-VL-HSA model")
    model = Qwen3VLHSAForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        enable_hsa=model_args.enable_hsa,
        chunk_spatial_size=model_args.chunk_spatial_size,
        chunk_topk=model_args.chunk_topk,
        hsa_layer_indices=model_args.hsa_layer_indices,
        prefer_triton=model_args.prefer_triton,
        enable_gumbel_noise=model_args.enable_gumbel_noise,
        enable_softmax=model_args.enable_softmax,
        torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float16,
        device_map=None if is_distributed else "auto",
        attn_implementation="flash_attention_2",
    )

    if is_distributed:
        device = torch.device(f"cuda:{training_args.local_rank}")
        model = model.to(device)
        logger.info(f"Model moved to device: {device}")

    model = freeze_model_for_hsa_training(model, training_args)

    if training_args.gradient_checkpointing:
        logger.info("Enabling gradient checkpointing")
        model.gradient_checkpointing_enable()

    logger.info("Loading full dataset")
    full_dataset = Qwen3VLHSADataset(
        data_path=data_args.data_path,
        image_folder=data_args.image_folder,
        processor=processor,
        max_length=data_args.max_length,
    )

    train_dataset = None
    eval_dataset = None

    if data_args.validation_split > 0:
        val_size = int(len(full_dataset) * data_args.validation_split)
        train_size = len(full_dataset) - val_size

        logger.info(f"Splitting dataset: total={len(full_dataset)}, train={train_size}, val={val_size}")

        train_dataset, eval_dataset = torch.utils.data.random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(data_args.val_seed)
        )

        logger.info(f"Dataset split complete - Train: {len(train_dataset)}, Val: {len(eval_dataset)}")
    else:
        train_dataset = full_dataset
        eval_dataset = None
        logger.info(f"No validation split - Train only: {len(train_dataset)}")


    data_collator = DataCollatorForVisionLanguage(processor=processor)

    logger.info("Initializing trainer with processor support")
    trainer = MemoryEfficientTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processor=processor,
    )

    logger.info("="*60)
    logger.info("Starting training")
    logger.info("="*60)

    if last_checkpoint:
        logger.info(f"✓ Resuming from checkpoint: {last_checkpoint}")
        trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        logger.info("✓ Starting fresh training")
        trainer.train()

    logger.info("="*60)
    logger.info("Saving final model and processor")
    logger.info("="*60)
    trainer.save_model(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)
    logger.info(f"✓ Model saved to: {training_args.output_dir}")
    logger.info(f"✓ Processor saved to: {training_args.output_dir}")

    logger.info("="*60)
    logger.info("Training completed successfully!")
    logger.info("="*60)


if __name__ == "__main__":
    main()