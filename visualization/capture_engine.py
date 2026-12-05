"""Observe selected decoder query rows without replacing model outputs."""
import argparse
import sys
from functools import partial

from query_selection import resolve_queries


def capture(root, image_path, request, cpu_threads):
    import torch
    import torch.nn.functional as F
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    sys.path.insert(0, str(root))
    from fovis.inference import load_model, predict, question_prompt
    from fovis.config import FOVISConfig
    import fovis.qwen3vl as integration
    import fovis.fovis_efficient as impl

    state = {"enabled": False, "maps": {}, "checks": [], "captured_layers": set()}
    originals = None
    try:
        cfg = request["inference"]
        model, processor, finish = load_model(argparse.Namespace(**cfg))
        torch.set_num_threads(cpu_threads)
        layers = request["layer_indices"]
        count = model.config.text_config.num_hidden_layers
        if not layers or len(layers) != len(set(layers)) or any(not isinstance(x, int) or not 0 <= x < count for x in layers):
            raise ValueError(f"LAYER_INDICES must be unique zero-based decoder indices in [0, {count - 1}]")
        prompt = question_prompt(request["question"], request["options"], False)
        warm = predict(model, processor, image_path, prompt, cfg["max_new_tokens"])
        if finish:
            finish()
        original_select = impl._select_remote_chunks
        original_interface = ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"]
        original_generate = model.generate
        originals = (original_select, original_interface, original_generate)

        def observe_select(gate, k):
            result = original_select(gate, k)
            if state.get("capture_route"):
                valid = ~gate.index_select(2, state["positions_tensor"]).isinf()
                active = torch.zeros_like(valid)
                active.scatter_(0, result[1].index_select(2, state["positions_tensor"]), True)
                state["active"] = active & valid
            return result

        def save_row(layer, q, k, v, real_output, allowed, position):
            n, heads, dim = q.shape
            group = heads // k.shape[1]
            query = q[position].float().reshape(k.shape[1], group, dim)
            logits = torch.einsum("hgd,nhd->hgn", query, k.float()).reshape(heads, n) / dim ** .5
            weights = logits.masked_fill(~allowed, -float("inf")).softmax(-1)
            reconstructed = torch.einsum("hgn,nhd->hgd", weights.reshape(k.shape[1], group, n), v.float()).reshape(heads, dim)
            expected = real_output[position].reshape(heads, dim).float()
            relative = ((reconstructed - expected).norm() / expected.norm().clamp_min(1e-8)).item()
            cosine = F.cosine_similarity(reconstructed.flatten(), expected.flatten(), dim=0).item()
            assert relative < .03 and cosine > .999, (layer, position, relative, cosine)
            assert not allowed[:, position + 1:].any()
            assert torch.allclose(weights.sum(-1), torch.ones(heads, device=q.device), atol=1e-5)
            visual = weights[:, state["visual"]].reshape(heads, *state["shape"]).cpu().numpy()
            key = f"L{layer}_p{position}"
            state["maps"][key + "_mean"] = visual.mean(0)
            state["checks"].append(dict(layer_idx=layer, position=position, relative_output_error=relative,
                output_cosine=cosine, visual_attention_mass=float(visual.sum((1, 2)).mean()), heads=heads))

        def routed(**kw):
            layer = integration._current_layer_idx_var.get()
            observe = state["enabled"] and layer in layers
            state["capture_route"] = observe
            try:
                result = impl.fovis_attn_varlen(**kw, text_guide_alpha=cfg["intent_alpha"])
            finally:
                state["capture_route"] = False
            if observe:
                q, k, v = kw["q"], kw["k"], kw["v"]
                n, heads, _ = q.shape
                group = heads // k.shape[1]
                chunks = impl.calc_chunks_visual_aware(kw["cu_seqlens"], kw["fovis_chunk_size"],
                    kw["visual_pos_mask_packed"], kw["visual_grid_sizes"])
                order = chunks.chunk_token_indices.long() if chunks.chunk_token_indices is not None else torch.arange(n, device=q.device)
                cuts = chunks.cu_chunk.cpu().tolist()
                candidates = chunks.filtered_chunk_indices.cpu().tolist()
                active = state.pop("active").reshape(chunks.num_filtered_chunk, k.shape[1], group, len(state["positions"])).any(2)
                for j, position in enumerate(state["positions"]):
                    offset = int(torch.where(order == position)[0].item())
                    local = next(i for i in range(len(cuts) - 1) if cuts[i] <= offset < cuts[i + 1])
                    allowed = torch.zeros((heads, n), dtype=torch.bool, device=q.device)
                    allowed[:, order[cuts[local]:offset + 1]] = True
                    for candidate, kvhead in active[:, :, j].nonzero().cpu().tolist():
                        chunk = candidates[candidate]
                        tokens = order[cuts[chunk]:cuts[chunk + 1]]
                        assert int(tokens.max()) <= position
                        assert not allowed[kvhead * group:(kvhead + 1) * group, tokens].any()
                        allowed[kvhead * group:(kvhead + 1) * group, tokens] = True
                    save_row(layer, q, k, v, result, allowed, position)
                state["captured_layers"].add(layer)
            return result

        base_interface = partial(integration.fovis_qwen3vl_llm_wrapper, routed,
            FOVISConfig(cfg["chunk_size"], cfg["topk"], cfg["intent_alpha"]))

        def interface(module, q, k, v, attention_mask=None, *a, **kw):
            result = base_interface(module, q, k, v, attention_mask, *a, **kw)
            layer = integration._current_layer_idx_var.get()
            # Initial dense layers: still capture just the requested causal rows.
            if state["enabled"] and layer in layers and layer not in state["captured_layers"] and q.shape[2] == k.shape[2] and q.shape[2] > 1:
                qp, kp, vp = (x[0].transpose(0, 1) for x in (q, k, v))
                n, heads, dim = qp.shape
                for position in state["positions"]:
                    allowed = (torch.arange(n, device=q.device)[None, :] <= position).expand(heads, n)
                    save_row(layer, qp, kp, vp, result[0][0].reshape(n, heads, dim), allowed, position)
                state["captured_layers"].add(layer)
            return result

        def generate(*a, **kw):
            ids = kw["input_ids"][0]
            if kw["input_ids"].shape[0] != 1 or len(kw["image_grid_thw"]) != 1:
                raise ValueError("This visualizer supports one image per prompt")
            groups, positions = resolve_queries(processor.tokenizer, ids.cpu().tolist(), request["question"], request["queries"], model.config.image_token_id)
            state.update(groups=groups, positions=positions, positions_tensor=torch.tensor(positions, device=ids.device))
            state["visual"] = ids == model.config.image_token_id
            frames, height, width = kw["image_grid_thw"][0].tolist()
            merge = model.config.vision_config.spatial_merge_size
            assert frames == 1
            state["shape"] = (height // merge, width // merge)
            assert int(state["visual"].sum()) == state["shape"][0] * state["shape"][1]
            return original_generate(*a, **kw)

        impl._select_remote_chunks = observe_select
        ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"] = interface
        model.generate = generate
        state["enabled"] = True
        result = predict(model, processor, image_path, prompt, cfg["max_new_tokens"])
        state["enabled"] = False
        assert sorted(state["captured_layers"]) == sorted(layers)
        assert len(state["checks"]) == len(layers) * len(state["positions"])
        assert result["generated_token_ids"] == warm["generated_token_ids"], "Observation changed the answer"
        return dict(layer_indices=layers, query_groups=state["groups"],
            positions=state["positions"], maps=state["maps"])
    finally:
        if originals:
            impl._select_remote_chunks, ALL_ATTENTION_FUNCTIONS["fovis_qwen3vl"], model.generate = originals
