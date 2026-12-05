import hashlib
import importlib
import inspect
import json
from functools import partial
from pathlib import Path


def load_fovis(base_model, checkpoint, config=None):
    from .config import FOVISConfig
    config = config or FOVISConfig()
    chunk_size, topk, alpha = config.fovis_chunk_size, config.fovis_topk, config.intent_alpha
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    impl = importlib.import_module("fovis.fovis_efficient")
    integration = importlib.import_module("fovis.qwen3vl")
    config_module = importlib.import_module("fovis.config")
    route_config = config
    routing_function = partial(impl.fovis_attn_varlen, text_guide_alpha=alpha)
    normal_interface = partial(integration.fovis_qwen3vl_llm_wrapper, routing_function, route_config)
    ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"] = normal_interface
    integration.patch_qwen3vl_forward(base_model)

    raw_config = json.loads((Path(checkpoint) / "adapter_config.json").read_text())
    accepted = set(inspect.signature(LoraConfig).parameters)
    unsupported = {k: v for k, v in raw_config.items() if k not in accepted}
    if any(value not in (None, {}, []) for value in unsupported.values()):
        raise ValueError(f"Unsupported nonempty adapter fields: {unsupported}")
    adapter_config = LoraConfig(**{k: v for k, v in raw_config.items() if k in accepted})
    model = PeftModel.from_pretrained(base_model, checkpoint, config=adapter_config,
                                     torch_dtype=torch.bfloat16, is_trainable=False)
    stored = load_file(str(Path(checkpoint) / "adapter_model.safetensors"), device="cpu")
    loaded = get_peft_model_state_dict(model)
    assert set(stored) == set(loaded), (set(stored) - set(loaded), set(loaded) - set(stored))
    for key in stored:
        actual = loaded[key].detach().cpu()
        expected = stored[key].to(dtype=actual.dtype)
        assert torch.equal(actual, expected), f"Adapter tensor mismatch: {key}"
    adapter_tensor_count = len(stored)
    del loaded, stored, actual, expected
    model = model.merge_and_unload().eval()
    assert not any("lora_" in name for name, _ in model.named_parameters())

    validation = {"route_calls": 0, "intent_calls": 0, "expected_intent_calls": 0,
                  "prefill_layers": [], "visual_grids": []}
    original_intent = impl._compute_text_guided_chunk_importance

    def track_intent(*args, **kwargs):
        result = original_intent(*args, **kwargs)
        validation["intent_calls"] += 1
        assert result is not None and torch.isfinite(result).all(), "Intent guidance was not computed"
        return result

    def track_routing(**kwargs):
        validation["route_calls"] += 1
        validation["prefill_layers"].append(integration._current_layer_idx_var.get())
        validation["visual_grids"].append(kwargs.get("visual_grid_sizes"))
        assert kwargs.get("q_gate") is not None and kwargs.get("k_gate") is not None
        assert kwargs.get("visual_grid_sizes"), "Missing 2D visual grids"
        
        
        chunks = impl.calc_chunks_visual_aware(
            kwargs["cu_seqlens"], chunk_size,
            kwargs.get("visual_pos_mask_packed"), kwargs.get("visual_grid_sizes"))
        if alpha > 0 and topk > 1 and chunks.num_filtered_chunk > 0:
            validation["expected_intent_calls"] += 1
        return routing_function(**kwargs)

    impl._compute_text_guided_chunk_importance = track_intent
    ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"] = partial(
        integration.fovis_qwen3vl_llm_wrapper, track_routing, route_config)

    source_files = {name: str(Path(module.__file__).resolve()) for name, module in
                    [("routing", impl), ("integration", integration), ("config", config_module)]}
    metadata = {
        "checkpoint": checkpoint, "chunk_size": chunk_size, "topk": topk, "intent_alpha": alpha,
        "adapter_tensors_verified": adapter_tensor_count, "lora_merged": True,
        "implementation": "FOVIS 2D spatial attention with intent guidance and two-max selection",
        "important_scope": "Preserves existing topk semantics (local + topk-1 routed candidates), GQA group-union routing, and dense cached decoding. Intent is mixed on visual candidate chunks for all queries.",
        "source_files": source_files,
        "source_sha256": {name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in source_files.items()},
    }

    def finish_warmup_validation():
        assert validation["route_calls"] > 0
        assert validation["intent_calls"] == validation["expected_intent_calls"], validation
        expected_layers = list(range(len(model.model.visual.deepstack_visual_indexes), model.config.text_config.num_hidden_layers))
        assert sorted(set(validation["prefill_layers"])) == expected_layers
        impl._compute_text_guided_chunk_importance = original_intent
        ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"] = normal_interface
        metadata["warmup_validation"] = validation
        print("FOVIS_VALIDATION", json.dumps(validation), flush=True)
        return metadata

    print("FOVIS_LOADED", json.dumps(metadata), flush=True)
    return model, metadata, finish_warmup_validation
