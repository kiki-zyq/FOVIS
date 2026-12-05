import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen3-VL-8B-Instruct")
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)

    use_fovis: bool = field(
        default=False,
        metadata={"help": "Enable FOVIS attention for efficient long-context processing"}
    )
    fovis_chunk_size: int = field(
        default=256,
        metadata={"help": "FOVIS chunk size (tokens per chunk)"}
    )
    fovis_topk: int = field(
        default=3,
        metadata={"help": "Local chunk plus remote chunk budget"}
    )

    fovis_alpha: float = field(default=0.0, metadata={"help": "SFT supports zero only; nonzero intent is inference-only in this release"})


@dataclass
class DataArguments:
    dataset_use: str = field(
        default="geollava",
        metadata={"help": "Dataset names separated by comma, e.g., 'geollava,llava'"}
    )
    dataset_config: Optional[str] = field(default=None, metadata={"help": "JSON mapping of dataset names to annotation/image paths"})
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)

    
    max_pixels: int = field(default=28 * 28 * 1280)
    min_pixels: int = field(default=28 * 28 * 256)

    
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    video_max_pixels: int = field(default=1024 * 28 * 28)
    video_min_pixels: int = field(default=256 * 28 * 28)
    video_fps: float = field(default=2.0)

    
    video_max_total_pixels: int = field(default=1664 * 28 * 28)
    video_min_total_pixels: int = field(default=256 * 28 * 28)

    
    model_type: str = field(default="qwen3vl")

    data_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional dataset-specific path"}
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=8192,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = field(default=None)
    vision_tower_lr: Optional[float] = field(default=None)

    
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.05)
