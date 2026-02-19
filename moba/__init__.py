from functools import partial
from typing import Optional

from .config import MoBAConfig
from .moba_efficient import moba_attn_varlen


def register_moba(config: MoBAConfig, model_type: str = "llama"):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if model_type == "qwen3vl":
        from .qwen3vl import moba_qwen3vl_wrapper, patch_qwen3vl_forward

        ALL_ATTENTION_FUNCTIONS["moba_qwen3vl"] = partial(
            moba_qwen3vl_wrapper,
            moba_attn_varlen,
            config,
        )

        # Store patch function for later use
        global _qwen3vl_patch_fn
        _qwen3vl_patch_fn = patch_qwen3vl_forward

        print(f"[MoBA] ✓ Registered for Qwen3-VL")
        print(f"[MoBA]   chunk_size={config.moba_chunk_size}, topk={config.moba_topk}")
        print(f"[MoBA]   Use: attn_implementation='moba_qwen3vl'")

    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def patch_qwen3vl_model(model):
    global _qwen3vl_patch_fn
    if _qwen3vl_patch_fn is None:
        raise RuntimeError(
            "Please call register_moba(config, model_type='qwen3vl') first"
        )
    _qwen3vl_patch_fn(model)
    print("[MoBA] ✓ Qwen3VL model patched successfully")

_qwen3vl_patch_fn = None


__all__ = [
    "MoBAConfig",
    "register_moba",
    "patch_qwen3vl_model",
    "moba_attn_varlen",
]