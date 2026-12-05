from functools import partial
from .config import FOVISConfig

__version__ = "0.1.0"
__all__ = ["FOVISConfig", "register_fovis", "patch_qwen3vl_model"]


def register_fovis(config: FOVISConfig, model_type: str = "qwen3vl"):
    if model_type != "qwen3vl":
        raise ValueError("This release supports dense Qwen3-VL models")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from .fovis_efficient import fovis_attn_varlen
    from .qwen3vl import fovis_qwen3vl_llm_wrapper
    routing = partial(fovis_attn_varlen, text_guide_alpha=config.intent_alpha)
    ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"] = partial(
        fovis_qwen3vl_llm_wrapper, routing, config)


def patch_qwen3vl_model(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from .qwen3vl import patch_qwen3vl_forward
    if "fovis_qwen3vl" not in ALL_ATTENTION_FUNCTIONS:
        raise RuntimeError("Call register_fovis(config) before patch_qwen3vl_model(model)")
    if getattr(model, "_fovis_release_patched", False):
        raise RuntimeError("This model has already been patched")
    patch_qwen3vl_forward(model)
    model._fovis_release_patched = True
