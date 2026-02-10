# Copyright 2025 Qwen3-VL-HSA Authors
# Licensed under the Apache License, Version 2.0

"""
Qwen3-VL with Hierarchical Sparse Attention (HSA) for Ultra-High Resolution Images
"""

from .configuration import (
    Qwen3VLHSAConfig,
    Qwen3VLHSAVisionConfig,
    Qwen3VLHSATextConfig,
)
from .modeling import (
    # Main model class
    Qwen3VLHSAForConditionalGeneration,
    Qwen3VLHSAPreTrainedModel,
    # HSA Core Components
    VisualChunkMemory,
    ChunkMemoryGenerator,
    VisualRetrievalLayer,
    VisualHSAAttention,
    HSALayer,
    HSAInjectedDecoderLayer,
    # Utility classes
    RMSNorm,
    # Output classes
    Qwen3VLHSAModelOutput,
    Qwen3VLHSACausalLMOutput,
    # Convenience function
    load_qwen3_vl_hsa,
)

__version__ = "0.1.0"
__author__ = "Qwen3-VL-HSA Authors"

__all__ = [
    # Version info
    "__version__",
    # Configuration classes
    "Qwen3VLHSAConfig",
    "Qwen3VLHSAVisionConfig",
    "Qwen3VLHSATextConfig",
    # Main model classes
    "Qwen3VLHSAForConditionalGeneration",
    "Qwen3VLHSAPreTrainedModel",
    # HSA Core Components
    "VisualChunkMemory",
    "ChunkMemoryGenerator",
    "VisualRetrievalLayer",
    "VisualHSAAttention",
    "HSALayer",
    "HSAInjectedDecoderLayer",
    # Utility classes
    "RMSNorm",
    # Output classes
    "Qwen3VLHSAModelOutput",
    "Qwen3VLHSACausalLMOutput",
    # Convenience function
    "load_qwen3_vl_hsa",
]


def register_auto_classes():
    """
    Register models with transformers AutoClasses for easy loading.

    After calling this function, you can use:
        >>> from transformers import AutoModelForVision2Seq
        >>> model = AutoModelForVision2Seq.from_pretrained(
        ...     "path/to/qwen3-vl-hsa",
        ...     trust_remote_code=True
        ... )
    """
    try:
        from transformers import AutoConfig, AutoModelForVision2Seq

        AutoConfig.register("qwen3_vl_hsa", Qwen3VLHSAConfig)
        AutoModelForVision2Seq.register(Qwen3VLHSAConfig, Qwen3VLHSAForConditionalGeneration)

        print(f"✓ Successfully registered Qwen3-VL-HSA v{__version__} with transformers AutoClasses")
        return True
    except ImportError as e:
        print(f"⚠ Warning: transformers not installed: {e}")
        return False
    except Exception as e:
        print(f"⚠ Warning: Failed to register AutoClasses: {e}")
        return False


def get_model_info():
    """Return information about the Qwen3-VL-HSA module."""
    return {
        "version": __version__,
        "description": "Qwen3-VL with Hierarchical Sparse Attention for Ultra-High Resolution Images",
        "architecture": "Decoupled Layer Injection (preserves official implementation)",
        "features": [
            "Spatial chunking of visual tokens (8x8 default)",
            "Landmark-based chunk retrieval",
            "Token-level sparse attention with softplus weights",
            "Decoupled chunk memory generation",
            "Independent ChunkMemoryGenerator module",
            "Support for 4K, 8K+ resolution images",
            "Compatible with both Qwen3-VL and Qwen2.5-VL",
            "Optional Triton kernel acceleration",
            "Gradient checkpointing support",
            "DeepStack visual features integration",
        ],
        "key_improvements_v04": [
            "Complete decoupling of chunk generation from vision encoding",
            "ChunkMemoryGenerator as independent module",
            "Preserves original get_image_features/get_video_features",
            "No modification to original Vision Merger",
            "Clear separation of concerns",
            "Easier to maintain and extend",
        ],
        "main_classes": [
            "Qwen3VLHSAForConditionalGeneration",
            "Qwen3VLHSAConfig",
            "ChunkMemoryGenerator",
            "HSAInjectedDecoderLayer",
            "VisualChunkMemory",
            "load_qwen3_vl_hsa",
        ],
        "usage_example": """
from qwen3_vl_hsa import load_qwen3_vl_hsa

# Load model with HSA
model = load_qwen3_vl_hsa(
    "Qwen/Qwen3-VL-2B-Instruct",
    enable_hsa=True,
    chunk_spatial_size=8,
    chunk_topk=8,
    hsa_layer_indices=[8, 16, 24],  # Choose layers without DeepStack
    prefer_triton=False,  # Set True to use Triton kernel
)

# Use like standard Qwen3-VL
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")

# Process high-resolution images efficiently
messages = [{"role": "user", "content": [
    {"type": "image", "image": "path/to/4k_image.jpg"},
    {"type": "text", "text": "Describe this image in detail."}
]}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=512)
response = processor.batch_decode(outputs, skip_special_tokens=True)[0]
        """,
    }


def print_model_info():
    """Print formatted model information."""
    info = get_model_info()

    print("=" * 80)
    print(f"Qwen3-VL-HSA v{info['version']}")
    print("=" * 80)
    print(f"\nDescription: {info['description']}")
    print(f"Architecture: {info['architecture']}")

    print("\nKey Features:")
    for feature in info['features']:
        print(f"  • {feature}")

    print("\nKey Improvements (v0.4.0 - Decoupled Architecture):")
    for improvement in info['key_improvements_v04']:
        print(f"  ✓ {improvement}")

    print("\nMain Classes:")
    for cls in info['main_classes']:
        print(f"  - {cls}")

    print("\n" + "=" * 80)

