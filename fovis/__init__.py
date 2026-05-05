from functools import partial
from typing import Optional

from .config import FOVISConfig
from .fovis_efficient import fovis_attn_varlen


def register_fovis(config: FOVISConfig, model_type: str = "llama"):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if model_type == "qwen3vl":
        from .qwen3vl import fovis_qwen3vl_llm_wrapper, patch_qwen3vl_forward

        ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"] = partial(
            fovis_qwen3vl_llm_wrapper,
            fovis_attn_varlen,
            config,
        )

        # Store patch function for later use
        global _qwen3vl_patch_fn
        _qwen3vl_patch_fn = patch_qwen3vl_forward

        print(f"[FOVIS] ✓ Registered for Qwen3-VL")
        print(f"[FOVIS]   chunk_size={config.fovis_chunk_size}, topk={config.fovis_topk}")
        print(f"[FOVIS]   Use: attn_implementation='fovis_qwen3vl'")

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def patch_qwen3vl_model(model):
    global _qwen3vl_patch_fn
    if _qwen3vl_patch_fn is None:
        raise RuntimeError(
            "Please call register_fovis(config, model_type='qwen3vl') first"
        )
    _qwen3vl_patch_fn(model)
    print("[FOVIS] ✓ Qwen3VL model patched successfully")

_qwen3vl_patch_fn = None


__all__ = [
    "FOVISConfig",
    "register_fovis",
    "patch_qwen3vl_model",
    "fovis_attn_varlen",
]
