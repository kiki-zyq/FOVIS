import logging
import torch
import types
import contextvars
from typing import Callable, Optional, Tuple, List
from flash_attn import flash_attn_func

logger = logging.getLogger(__name__)


_visual_pos_mask_var: contextvars.ContextVar = contextvars.ContextVar(
    'visual_pos_mask', default=None
)
_current_layer_idx_var: contextvars.ContextVar = contextvars.ContextVar(
    'current_layer_idx', default=None
)
_deepstack_num_layers_var: contextvars.ContextVar = contextvars.ContextVar(
    'deepstack_num_layers', default=0
)
_cu_seqlens_var: contextvars.ContextVar = contextvars.ContextVar(
    'cu_seqlens', default=None
)
_max_seqlen_var: contextvars.ContextVar = contextvars.ContextVar(
    'max_seqlen', default=None
)
_visual_packed_var: contextvars.ContextVar = contextvars.ContextVar(
    'visual_packed', default=None
)
_needs_unpad_var: contextvars.ContextVar = contextvars.ContextVar(
    'needs_unpad', default=False
)
_attention_mask_bool_var: contextvars.ContextVar = contextvars.ContextVar(
    'attention_mask_bool', default=None
)

_pre_rope_q_var: contextvars.ContextVar = contextvars.ContextVar(
    'pre_rope_q', default=None
)
_pre_rope_k_var: contextvars.ContextVar = contextvars.ContextVar(
    'pre_rope_k', default=None
)


_visual_grid_sizes_var: contextvars.ContextVar = contextvars.ContextVar(
    'visual_grid_sizes', default=None
)

_patched_text_model = None


def hf_to_fa(x: torch.Tensor) -> torch.Tensor:
    """[B, H, S, D]  →  [S_total, H, D]  (varlen / flash-attn format)."""
    x = x.permute(0, 2, 1, 3).contiguous()   
    if _needs_unpad_var.get():
        return x[_attention_mask_bool_var.get()]
    return x.view(-1, x.shape[2], x.shape[3])


def fa_to_hf(x: torch.Tensor, batch: int, seq_len: int) -> torch.Tensor:
    """[S_total, H, D]  →  [B, S, H*D]  (HuggingFace format)."""
    heads, head_dim = x.shape[1], x.shape[2]
    if _needs_unpad_var.get():
        out = torch.zeros(batch, seq_len, heads * head_dim, dtype=x.dtype, device=x.device)
        out[_attention_mask_bool_var.get()] = x.view(-1, heads * head_dim)
        return out
    return x.view(batch, seq_len, heads * head_dim)


def build_cu_seqlens(
    attention_mask: Optional[torch.Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, int]:
    if attention_mask is not None:
        lengths = attention_mask.sum(dim=1).to(torch.int32)
        max_seqlen = int(lengths.max().item())
        if (lengths == seq_len).all():
            cu_seqlens = torch.arange(
                0, (batch_size + 1) * seq_len, seq_len,
                dtype=torch.int32, device=device
            )
        else:
            cu_seqlens = torch.cat([
                torch.zeros(1, dtype=torch.int32, device=device),
                lengths.cumsum(0)
            ])
    else:
        max_seqlen = seq_len
        cu_seqlens = torch.arange(
            0, (batch_size + 1) * seq_len, seq_len,
            dtype=torch.int32, device=device
        )
    return cu_seqlens, max_seqlen


def pack_visual_pos_mask(
    visual_pos_mask: Optional[torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if visual_pos_mask is None:
        return None
    visual_pos_mask = visual_pos_mask.to(device)
    if attention_mask is not None:
        packed = visual_pos_mask[attention_mask.to(device).bool()]
    else:
        packed = visual_pos_mask.reshape(-1)
    return packed




def _image_thw_to_grid_sizes(
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
) -> List[Tuple[int, int]]:
    sizes: List[Tuple[int, ...]] = []
    for i in range(grid_thw.shape[0]):
        t, h, w = grid_thw[i].tolist()
        t, h, w = int(t), int(h), int(w)
        h_merged = h // spatial_merge_size
        w_merged = w // spatial_merge_size
        if t == 1:
            sizes.append((h_merged, w_merged))           
        else:
            
            sizes.append((t, h_merged, w_merged))         
    return sizes


def _video_thw_to_grid_sizes(
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
) -> List[Tuple[int, int, int]]:
    sizes: List[Tuple[int, int, int]] = []
    for i in range(grid_thw.shape[0]):
        t, h, w = grid_thw[i].tolist()
        t, h, w = int(t), int(h), int(w)
        h_merged = h // spatial_merge_size
        w_merged = w // spatial_merge_size
        sizes.append((t, h_merged, w_merged))             
    return sizes




def extract_visual_grid_sizes(
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    spatial_merge_size: int = 2,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
    video_token_id: Optional[int] = None,
) -> Optional[List[Tuple[int, ...]]]:
    if image_grid_thw is None and video_grid_thw is None:
        logger.info("[FOVIS] no grid_thw provided, falling back to 1D chunking")
        return None

    
    image_sizes = _image_thw_to_grid_sizes(image_grid_thw, spatial_merge_size) if image_grid_thw is not None else []
    video_sizes = _video_thw_to_grid_sizes(video_grid_thw, spatial_merge_size) if video_grid_thw is not None else []

    
    if not video_sizes:
        logger.info(f"[FOVIS] image-only grid_sizes (post-merge): {image_sizes}")
        return image_sizes if image_sizes else None
    if not image_sizes:
        logger.info(f"[FOVIS] video-only grid_sizes (post-merge): {video_sizes}")
        return video_sizes if video_sizes else None

    
    if input_ids is None or image_token_id is None or video_token_id is None:
        logger.warning(
            "[FOVIS] Both image and video present but cannot determine ordering "
            "(missing input_ids or token IDs). Falling back to image-first order."
        )
        return image_sizes + video_sizes

    
    grid_sizes: List[Tuple[int, ...]] = []
    img_idx, vid_idx = 0, 0
    video_frames_to_skip = 0  

    for row in range(input_ids.shape[0]):
        row_ids = input_ids[row]
        is_image = (row_ids == image_token_id)
        is_video = (row_ids == video_token_id)
        is_visual_tok = is_image | is_video

        
        region_starts = torch.zeros_like(is_visual_tok)
        region_starts[0] = is_visual_tok[0]
        if row_ids.shape[0] > 1:
            region_starts[1:] = is_visual_tok[1:] & ~is_visual_tok[:-1]

        for pos in region_starts.nonzero(as_tuple=True)[0]:
            tok = row_ids[pos].item()

            if tok == image_token_id:
                if img_idx < len(image_sizes):
                    grid_sizes.append(image_sizes[img_idx])
                    img_idx += 1

            elif tok == video_token_id:
                
                
                
                
                
                
                if video_frames_to_skip > 0:
                    video_frames_to_skip -= 1
                    continue

                if vid_idx < len(video_sizes):
                    entry = video_sizes[vid_idx]
                    grid_sizes.append(entry)
                    
                    if len(entry) == 3:
                        video_frames_to_skip = entry[0] - 1
                    vid_idx += 1

    logger.info(f"[FOVIS] interleaved grid_sizes (post-merge): {grid_sizes}")
    return grid_sizes if grid_sizes else None




def fovis_qwen3vl_llm_wrapper(
    fovis_impl: Callable,
    fovis_config,
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *args,
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    batch, q_heads, q_len, head_dim = query.shape
    _, kv_heads, kv_len, _ = key.shape
    device = query.device

    is_prefill = (q_len == kv_len)

    if is_prefill:
        layer_idx = _current_layer_idx_var.get()
        deepstack_num_layers = _deepstack_num_layers_var.get()
        use_fovis = (layer_idx is None) or (layer_idx >= deepstack_num_layers)

        if use_fovis:
            cur_device = query.device

            cu_seqlens = _cu_seqlens_var.get()
            if cu_seqlens is None:
                text_model = _patched_text_model
                cu_seqlens = text_model._fovis_cu_seqlens
                max_seqlen = text_model._fovis_max_seqlen
                visual_pos_mask_packed = text_model._fovis_visual_packed
                visual_grid_sizes = text_model._fovis_visual_grid_sizes
                _needs_unpad_var.set(text_model._fovis_needs_unpad)
                _attention_mask_bool_var.set(text_model._fovis_attention_mask_bool)
            else:
                max_seqlen = _max_seqlen_var.get()
                visual_pos_mask_packed = _visual_packed_var.get()
                visual_grid_sizes = _visual_grid_sizes_var.get()

            cu_seqlens = cu_seqlens.to(cur_device)
            if visual_pos_mask_packed is not None:
                visual_pos_mask_packed = visual_pos_mask_packed.to(cur_device)

            pre_rope_q = _pre_rope_q_var.get()
            pre_rope_k = _pre_rope_k_var.get()

            q_gate = hf_to_fa(pre_rope_q.to(cur_device)) if pre_rope_q is not None else None
            k_gate = hf_to_fa(pre_rope_k.to(cur_device)) if pre_rope_k is not None else None

            out = fovis_impl(
                q=hf_to_fa(query),
                k=hf_to_fa(key),
                v=hf_to_fa(value),
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                fovis_chunk_size=fovis_config.fovis_chunk_size,
                fovis_topk=fovis_config.fovis_topk,
                visual_pos_mask_packed=visual_pos_mask_packed,
                q_gate=q_gate,
                k_gate=k_gate,
                visual_grid_sizes=visual_grid_sizes,
            )
            out = fa_to_hf(out, batch, q_len)

        else:
            flash_interface = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
            out, _ = flash_interface(
                module, query, key, value, attention_mask,
                dropout=dropout, scaling=scaling, **kwargs,
            )
            out = out.reshape(batch, q_len, q_heads * head_dim)
    else:
        flash_interface = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
        out, _ = flash_interface(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, **kwargs,
        )
        out = out.reshape(batch, q_len, q_heads * head_dim)

    return out, None



def patch_qwen3vl_forward(model) -> None:
    global _patched_text_model

    model.model.language_model.config._attn_implementation = "fovis_qwen3vl"
    assert model.model.language_model.config._attn_implementation == "fovis_qwen3vl"
    assert model.model.visual.config._attn_implementation != "fovis_qwen3vl"

    text_model = model.model.language_model
    _patched_text_model = text_model
    deepstack_num_layers = len(model.model.visual.deepstack_visual_indexes)


    class LayerIdxWrapper(torch.nn.Module):
        def __init__(self, layer, idx):
            super().__init__()
            self._layer = layer
            self._idx = idx

        def forward(self, *args, **kwargs):
            token = _current_layer_idx_var.set(self._idx)
            try:
                return self._layer(*args, **kwargs)
            finally:
                _current_layer_idx_var.reset(token)

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self._layer, name)

    text_model.layers = torch.nn.ModuleList([
        LayerIdxWrapper(layer, idx)
        for idx, layer in enumerate(text_model.layers)
    ])


    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextAttention
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError as e:
        raise ImportError(
            "Could not import Qwen3VL attention classes. "
            "Make sure you have a recent version of transformers installed."
        ) from e

    def _make_pre_rope_capturing_forward(attn_instance):
        def patched_forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple,
            attention_mask,
            past_key_values=None,
            **kwargs,
        ):
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)

            q_pre = self.q_norm(
                self.q_proj(hidden_states).view(hidden_shape)
            ).transpose(1, 2)
            k_pre = self.k_norm(
                self.k_proj(hidden_states).view(hidden_shape)
            ).transpose(1, 2)
            v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            tok_q = _pre_rope_q_var.set(q_pre)
            tok_k = _pre_rope_k_var.set(k_pre)

            try:
                cos, sin = position_embeddings
                q_post, k_post = apply_rotary_pos_emb(q_pre, k_pre, cos, sin)

                if past_key_values is not None:
                    k_post, v = past_key_values.update(k_post, v, self.layer_idx)

                attention_interface: Callable = ALL_ATTENTION_FUNCTIONS[
                    self.config._attn_implementation
                ]
                attn_output, attn_weights = attention_interface(
                    self,
                    q_post,
                    k_post,
                    v,
                    attention_mask,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    scaling=self.scaling,
                    **kwargs,
                )
            finally:
                _pre_rope_q_var.reset(tok_q)
                _pre_rope_k_var.reset(tok_k)

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

        return types.MethodType(patched_forward, attn_instance)

    patched_count = 0
    for layer_wrapper in text_model.layers:
        real_layer = layer_wrapper._layer
        attn = real_layer.self_attn
        if isinstance(attn, Qwen3VLTextAttention):
            attn.forward = _make_pre_rope_capturing_forward(attn)
            patched_count += 1

    if patched_count == 0:
        raise RuntimeError(
            "patch_qwen3vl_forward: no Qwen3VLTextAttention instances found. "
            "Pre-RoPE capture patch was not applied."
        )

    
    
    
    outer_model = model.model  
    _orig_outer_forward = outer_model.forward

    def _outer_forward_wrapper(self_outer, *args, **kwargs):
        
        
        self_outer._fovis_image_grid_thw = kwargs.get('image_grid_thw', None)
        self_outer._fovis_video_grid_thw = kwargs.get('video_grid_thw', None)
        self_outer._fovis_input_ids = kwargs.get('input_ids', None)

        return _orig_outer_forward(*args, **kwargs)

    import types as _types
    outer_model.forward = _types.MethodType(_outer_forward_wrapper, outer_model)

    
    
    
    _orig_forward = text_model.forward

    def patched_forward(
        *args,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        **kwargs,
    ):
        attention_mask = kwargs.get('attention_mask', None)

        _input_tensor = None
        if attention_mask is not None:
            _input_tensor = attention_mask
        else:
            if args:
                _input_tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
            if _input_tensor is None:
                for key in ['inputs_embeds', 'input_ids']:
                    v = kwargs.get(key)
                    if isinstance(v, torch.Tensor):
                        _input_tensor = v
                        break
        if _input_tensor is None:
            raise RuntimeError(
                f"patched_forward: cannot find any input tensor. kwargs={list(kwargs.keys())}"
            )
        device = _input_tensor.device

        if attention_mask is not None:
            batch_size, seq_len = attention_mask.shape
        else:
            batch_size, seq_len = _input_tensor.shape[0], _input_tensor.shape[1]

        cu_seqlens, max_seqlen = build_cu_seqlens(attention_mask, batch_size, seq_len, device)
        visual_packed = pack_visual_pos_mask(visual_pos_masks, attention_mask, device)

        
        image_grid_thw = getattr(outer_model, '_fovis_image_grid_thw', None)
        video_grid_thw = getattr(outer_model, '_fovis_video_grid_thw', None)
        merge_size = getattr(outer_model.visual, 'spatial_merge_size', 2)
        image_token_id = getattr(outer_model.config, 'image_token_id', None)
        video_token_id = getattr(outer_model.config, 'video_token_id', None)
        orig_input_ids = getattr(outer_model, '_fovis_input_ids', None)

        
        visual_grid_sizes = extract_visual_grid_sizes(
            image_grid_thw, video_grid_thw,
            merge_size, orig_input_ids, image_token_id, video_token_id,
        )

        if attention_mask is not None:
            attention_mask_bool = attention_mask.to(device).bool()
            needs_unpad = not bool(attention_mask_bool.all().item())
        else:
            attention_mask_bool = None
            needs_unpad = False

        text_model._fovis_cu_seqlens = cu_seqlens
        text_model._fovis_max_seqlen = max_seqlen
        text_model._fovis_visual_packed = visual_packed
        text_model._fovis_needs_unpad = needs_unpad
        text_model._fovis_attention_mask_bool = attention_mask_bool
        text_model._fovis_visual_grid_sizes = visual_grid_sizes

        t_mask   = _visual_pos_mask_var.set(visual_pos_masks)
        t_n      = _deepstack_num_layers_var.set(deepstack_num_layers)
        t_cu     = _cu_seqlens_var.set(cu_seqlens)
        t_max    = _max_seqlen_var.set(max_seqlen)
        t_packed = _visual_packed_var.set(visual_packed)
        t_unpad  = _needs_unpad_var.set(needs_unpad)
        t_ambool = _attention_mask_bool_var.set(attention_mask_bool)
        t_grid   = _visual_grid_sizes_var.set(visual_grid_sizes)
        try:
            return _orig_forward(
                *args,
                visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_visual_embeds,
                **kwargs,
            )
        finally:
            _visual_pos_mask_var.reset(t_mask)
            _deepstack_num_layers_var.reset(t_n)
            _cu_seqlens_var.reset(t_cu)
            _max_seqlen_var.reset(t_max)
            _visual_packed_var.reset(t_packed)
            _needs_unpad_var.reset(t_unpad)
            _attention_mask_bool_var.reset(t_ambool)
            _visual_grid_sizes_var.reset(t_grid)

    text_model.forward = patched_forward