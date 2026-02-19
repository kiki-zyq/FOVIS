import torch
import contextvars
from typing import Callable, Optional, Tuple
from flash_attn import flash_attn_func


_visual_pos_mask_var: contextvars.ContextVar = contextvars.ContextVar(
    'visual_pos_mask', default=None
)


def hf_to_fa(x: torch.Tensor):
    return x.permute(0, 2, 1, 3).reshape(-1, x.shape[1], x.shape[3])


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
    batch_size: int,
    seq_len: int,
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


def moba_qwen3vl_wrapper(
    moba_impl: Callable,
    moba_config,
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *args,
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    patch_vision: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """
    Args:
        query/key/value: [batch, heads, seqlen, head_dim]
        patch_vision: if False, Vision Encoder uses standard bidirectional flash_attn
    Returns:
        attn_output: [batch, q_len, q_heads * head_dim]
    """
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionAttention
        is_vision = isinstance(module, Qwen3VLVisionAttention)
    except ImportError:
        is_vision = not getattr(module, 'is_causal', True)

    if is_vision and not patch_vision:
        batch, q_heads, q_len, head_dim = query.shape
        out = flash_attn_func(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=dropout,
            softmax_scale=scaling,
            causal=False,  # vision encoder is bidirectional
        )
        return out.reshape(batch, q_len, q_heads * head_dim), None

    batch, q_heads, q_len, head_dim = query.shape
    _, kv_heads, kv_len, _ = key.shape
    device = query.device

    if q_len == kv_len:
        # prefill: use MoBA
        cu_seqlens, max_seqlen = build_cu_seqlens(attention_mask, batch, kv_len, device)
        visual_pos_mask_packed = pack_visual_pos_mask(
            _visual_pos_mask_var.get(), attention_mask, batch, q_len, device
        )
        out = moba_impl(
            q=hf_to_fa(query),
            k=hf_to_fa(key),
            v=hf_to_fa(value),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            moba_chunk_size=moba_config.moba_chunk_size,
            moba_topk=moba_config.moba_topk,
            visual_pos_mask_packed=visual_pos_mask_packed,
        )
        out = out.view(batch, q_len, q_heads * head_dim)
    else:
        # decode: standard flash_attn (handles GQA natively)
        out = flash_attn_func(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            dropout_p=dropout,
            softmax_scale=scaling,
            causal=True,
        )
        out = out.reshape(batch, q_len, q_heads * head_dim)

    return out, None


def patch_qwen3vl_forward(model) -> None:
    """Patch Qwen3VL language model forward to inject visual_pos_mask via context var."""
    text_model = model.model.language_model
    _orig_forward = text_model.forward

    def patched_forward(*args, visual_pos_masks=None, **kwargs):
        token = _visual_pos_mask_var.set(visual_pos_masks)
        try:
            return _orig_forward(*args, visual_pos_masks=visual_pos_masks, **kwargs)
        finally:
            _visual_pos_mask_var.reset(token)

    text_model.forward = patched_forward
    print("[MoBA] Qwen3VL text model forward patched for visual_pos_mask support")