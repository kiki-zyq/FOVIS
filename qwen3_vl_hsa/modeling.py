# Copyright 2025 kiki!!
# Licensed under the Apache License, Version 2.0

"""
Qwen3-VL with Hierarchical Sparse Attention (HSA) for Ultra-High Resolution Images.
"""

import math
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from transformers import PreTrainedModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils import logging

logger = logging.get_logger(__name__)

def _safe_get_module_device(module):
    """Safely get module device, handling DataParallel cases."""
    try:
        return next(module.parameters()).device
    except StopIteration:
        try:
            return next(module.buffers()).device
        except StopIteration:
            for child in module.children():
                try:
                    device = _safe_get_module_device(child)
                    if device is not None:
                        return device
                except (StopIteration, RuntimeError):
                    continue
            return torch.device('cpu')


@dataclass
class Qwen3VLHSAModelOutput(BaseModelOutputWithPast):
    """Output class that includes rope_deltas for Qwen3-VL."""
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    rope_deltas: Optional[torch.LongTensor] = None


@dataclass
class Qwen3VLHSACausalLMOutput(CausalLMOutputWithPast):
    """Output class for causal LM that includes rope_deltas."""
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    rope_deltas: Optional[torch.LongTensor] = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return self.weight * x_normed


class VisualChunkMemory:
    """Container for visual chunk memory used in HSA."""

    def __init__(
        self,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        lmk_embs: torch.Tensor,
        num_chunks: int,
        chunk_size: int,
        chunk_to_image: Optional[torch.Tensor] = None,
        valid_chunk_mask: Optional[torch.Tensor] = None,
    ):
        self.mem_k = mem_k
        self.mem_v = mem_v
        self.lmk_embs = lmk_embs
        self.num_chunks = num_chunks
        self.chunk_size = chunk_size
        self.chunk_to_image = chunk_to_image
        self.valid_chunk_mask = valid_chunk_mask

    def to(self, device=None, dtype=None):
        """Move all tensors to specified device/dtype."""
        if device is not None or dtype is not None:
            current_device = self.mem_k.device
            current_dtype = self.mem_k.dtype

            if (device is None or current_device == device) and \
               (dtype is None or current_dtype == dtype):
                return self

            self.mem_k = self.mem_k.to(device=device, dtype=dtype)
            self.mem_v = self.mem_v.to(device=device, dtype=dtype)
            self.lmk_embs = self.lmk_embs.to(device=device, dtype=dtype)

            if self.chunk_to_image is not None:
                self.chunk_to_image = self.chunk_to_image.to(device=device)
            if self.valid_chunk_mask is not None:
                self.valid_chunk_mask = self.valid_chunk_mask.to(device=device)
        return self

    def expand_batch(self, batch_size: int):
        """Expand batch dimension (currently a no-op for shared memory)."""
        return self

    @classmethod
    def merge(cls, mem1: 'VisualChunkMemory', mem2: 'VisualChunkMemory') -> 'VisualChunkMemory':
        """Merge two chunk memories (e.g., image + video)."""
        valid_mask = None
        if mem1.valid_chunk_mask is not None and mem2.valid_chunk_mask is not None:
            valid_mask = torch.cat([mem1.valid_chunk_mask, mem2.valid_chunk_mask], dim=1)

        return cls(
            mem_k=torch.cat([mem1.mem_k, mem2.mem_k], dim=1),
            mem_v=torch.cat([mem1.mem_v, mem2.mem_v], dim=1),
            lmk_embs=torch.cat([mem1.lmk_embs, mem2.lmk_embs], dim=1),
            num_chunks=mem1.num_chunks + mem2.num_chunks,
            chunk_size=mem1.chunk_size,
            chunk_to_image=torch.cat([
                mem1.chunk_to_image,
                mem2.chunk_to_image + mem1.num_chunks
            ]) if mem1.chunk_to_image is not None else None,
            valid_chunk_mask=valid_mask,
        )


class VisualRetrievalLayer(nn.Module):
    """Token-level retrieval layer for HSA."""

    def __init__(self, config, layer_idx: int = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.retrieval_dim = config.retrieval_dim
        self.num_retrieval_heads = config.num_retrieval_heads
        self.retrieval_head_dim = self.retrieval_dim // self.num_retrieval_heads
        self.chunk_topk = config.chunk_topk
        self.chunk_size = config.chunk_size
        self.block_q = 1

        self.pre_norm = RMSNorm(self.hidden_size)
        self.query_proj = nn.Linear(self.hidden_size, self.retrieval_dim, bias=False)

        self.enable_lmk_norm = getattr(config, 'enable_lmk_norm', True)
        if self.enable_lmk_norm:
            self.lmk_q_norm = RMSNorm(self.retrieval_head_dim)
            self.lmk_k_norm = RMSNorm(self.retrieval_head_dim)

        self.enable_gumbel_noise = getattr(config, 'enable_gumbel_noise', True)
        self.enable_softmax = getattr(config, 'enable_softmax', False)
        self.gumbel_temperature = getattr(config, 'gumbel_temperature', 0.5)

        self._init_weights(config)

        self._forward_count = 0
        self._backward_count = 0

        logger.info(f"VisualRetrievalLayer {layer_idx}: Gumbel={self.enable_gumbel_noise}, "
                    f"Softmax={self.enable_softmax}")

    def _init_weights(self, config):
        std = config.initializer_range
        self.query_proj.weight.data.normal_(mean=0.0, std=std)

    def _apply_all_masks(
        self,
        scores: torch.Tensor,
        chunk_memory,
        N: int,
        L: int,
        num_chunks: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Apply masks to retrieval scores.

        Only applies:
        1. Padding mask - invalid chunks (padded regions)
        2. Batch mask - cross-sample isolation
        """


        if chunk_memory.valid_chunk_mask is not None:

            padding_mask = chunk_memory.valid_chunk_mask.to(device)  # [1, C]
            padding_mask = padding_mask[:, None, None, :]  # [1, 1, 1, C]
            scores = scores.masked_fill(~padding_mask, float('-inf'))

        if chunk_memory.chunk_to_image is not None:
            batch_ids = torch.arange(N, device=device).view(N, 1, 1, 1)  # [N, 1, 1, 1]
            chunk_owner_ids = chunk_memory.chunk_to_image.to(device).view(1, 1, 1, num_chunks)  # [1, 1, 1, C]
            batch_mask = (batch_ids == chunk_owner_ids)  # [N, 1, 1, C]
            scores = scores.masked_fill(~batch_mask, float('-inf'))

        return scores

    def _differentiable_topk(
        self,
        scores: torch.Tensor,
        topk: int,
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Differentiable Top-K selection with robust handling of all-masked rows.

        Uses Gumbel-Softmax for training to ensure all chunks receive gradients.
        Falls back to safe uniform weights for completely masked tokens.
        """
        N, L, h, C = scores.shape
        mask_all_invalid = (scores <= -1e9).all(dim=-1, keepdim=True)  # [N, L, h, 1]
        scores_safe = torch.where(
            scores == float('-inf'),
            torch.tensor(-1e9, dtype=scores.dtype, device=device),
            scores
        )

        if self.enable_gumbel_noise and self.training:

            uniform = torch.rand_like(scores_safe)
            uniform = uniform.clamp(min=1e-10, max=1.0 - 1e-10)
            gumbel = -torch.log(-torch.log(uniform))
            gumbel = gumbel.clamp(min=-10.0, max=10.0)

            scores_noisy = (scores_safe + gumbel) / self.gumbel_temperature
        else:
            scores_noisy = scores_safe / self.gumbel_temperature
        if self.enable_softmax or self.training:
            scores_max = scores_noisy.max(dim=-1, keepdim=True)[0]
            scores_centered = scores_noisy - scores_max
            exp_scores = torch.exp(scores_centered)
            sum_exp = exp_scores.sum(dim=-1, keepdim=True).clamp(min=1e-10)
            probs = exp_scores / sum_exp

            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)

        else:
            probs = F.softplus(scores_noisy)
            probs = probs / (probs.sum(dim=-1, keepdim=True).clamp(min=1e-10))

        topk_probs, indices = torch.topk(probs, k=topk, dim=-1)

        sum_topk = topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-10)
        weights = topk_probs / sum_topk

        weights = torch.where(
            mask_all_invalid.expand(-1, -1, -1, topk),
            torch.zeros_like(weights),
            weights
        )

        if self.training and torch.isnan(weights).any():
            num_nan = torch.isnan(weights).sum().item()
            logger.error(
                f"Layer {self.layer_idx}: NaN in weights after all protections! "
                f"NaN count: {num_nan}, "
                f"all_invalid rows: {mask_all_invalid.sum().item()}"
            )

            weights = torch.nan_to_num(weights, nan=0.0)
            zero_rows = (weights.sum(dim=-1, keepdim=True) == 0)
            weights = torch.where(
                zero_rows.expand_as(weights),
                torch.ones_like(weights) / topk,
                weights
            )

        return weights, indices

    def forward(
        self,
        hidden_states: torch.Tensor,
        chunk_memory,
        num_kv_heads: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with gradient tracking."""
        self._forward_count += 1
        target_device = hidden_states.device
        N, L, D = hidden_states.shape

        lmk_embs = chunk_memory.lmk_embs.to(target_device)
        num_chunks = chunk_memory.num_chunks

        normed = self.pre_norm(hidden_states[:, 0::self.block_q, :])
        q_emb = self.query_proj(normed)
        q_emb = rearrange(q_emb, 'N L (h d) -> N L h d', h=self.num_retrieval_heads)

        if self.enable_lmk_norm:
            q_emb = self.lmk_q_norm(q_emb)
            lmk_embs = self.lmk_k_norm(lmk_embs)

        scores = torch.einsum('N L h d, N C h d -> N L h C', q_emb, lmk_embs)
        scores = scores / math.sqrt(self.retrieval_head_dim)

        scores = self._apply_all_masks(
            scores, chunk_memory, N, L, num_chunks, target_device
        )

        topk = min(self.chunk_topk, num_chunks)
        weights, indices = self._differentiable_topk(scores, topk, target_device)

        if self.num_retrieval_heads == 1 and num_kv_heads > 1:
            weights = weights.expand(-1, -1, num_kv_heads, -1).contiguous()
            indices = indices.expand(-1, -1, num_kv_heads, -1).contiguous()

        if self.training and weights.requires_grad:
            def backward_counter_hook(grad):
                self._backward_count += 1
                if torch.isnan(grad).any():
                    logger.error(
                        f"Layer {self.layer_idx}: NaN gradient in retrieval weights!"
                    )
                return grad
            weights.register_hook(backward_counter_hook)

        return weights, indices


class VisualHSAAttention(nn.Module):
    """HSA Attention with token-level retrieval support."""

    def __init__(self, config, layer_idx: int = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.chunk_size = config.chunk_size

        self.pre_norm = RMSNorm(self.hidden_size)
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.enable_qk_norm = getattr(config, 'enable_qk_norm', True)
        if self.enable_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)

        self.enable_softmax1 = getattr(config, 'enable_softmax1', False)
        self.sm_n = 1.0 if self.enable_softmax1 else 0.0

        self.prefer_triton = getattr(config, 'prefer_triton', False)
        self._triton_logged = False

        self._forward_count = 0
        self._backward_count = 0

        self._init_weights(config)

    def _init_weights(self, config):
        std = config.initializer_range
        self.q_proj.weight.data.normal_(mean=0.0, std=std)
        self.o_proj.weight.data.normal_(mean=0.0, std=std)

    def forward(
        self,
        hidden_states: torch.Tensor,
        chunk_memory: VisualChunkMemory,
        weights: torch.Tensor,
        indices: torch.Tensor,
        use_triton: bool = None,
    ) -> torch.Tensor:
        """Token-level sparse attention."""
        self._forward_count += 1
        target_device = hidden_states.device
        residual = hidden_states
        hidden_states = self.pre_norm(hidden_states)

        N, L, _ = hidden_states.shape

        q = self.q_proj(hidden_states)
        q = rearrange(q, 'N L (h d) -> N L h d', h=self.num_heads)

        if self.enable_qk_norm:
            q = self.q_norm(q)

        mem_k = chunk_memory.mem_k.to(target_device)
        mem_v = chunk_memory.mem_v.to(target_device)
        sm_scale = 1.0 / math.sqrt(self.head_dim)

        if use_triton is None:
            use_triton = self.prefer_triton

        if use_triton:
            try:
                from .ops.hsa_triton import HSA
                q = q.contiguous()
                weights = weights.contiguous()
                indices = indices.contiguous()
                context = HSA(
                    q=q, k=mem_k, v=mem_v,
                    weights=weights, indices=indices,
                    sm_n=self.sm_n, chunk_size=self.chunk_size,
                    sm_scale=sm_scale
                )
                if not self._triton_logged:
                    logger.info(f"HSA Layer {self.layer_idx}: Using Triton kernel")
                    self._triton_logged = True
            except (ImportError, Exception) as e:
                logger.warning_once(f"HSA Triton failed, falling back to PyTorch: {e}")
                context = self._hsa_reference(q, mem_k, mem_v, weights, indices, sm_scale)
        else:
            context = self._hsa_reference(q, mem_k, mem_v, weights, indices, sm_scale)
            if not self._triton_logged:
                logger.info(f"HSA Layer {self.layer_idx}: Using PyTorch reference")
                self._triton_logged = True

        context = rearrange(context, 'N L h d -> N L (h d)')
        output = self.o_proj(context)

        result = residual + output

        if self.training and result.requires_grad:
            def backward_counter_hook(grad):
                self._backward_count += 1
                return grad
            result.register_hook(backward_counter_hook)

        return result

    def _hsa_reference(self, q, k, v, weights, indices, sm_scale):
        """PyTorch reference implementation with CORRECT checkpointing."""
        from torch.utils.checkpoint import checkpoint

        N, L, H, D = q.shape
        _, _, num_kv_heads, topk = indices.shape
        chunk_size = self.chunk_size
        num_kv_groups = H // num_kv_heads
        k_pool = k.squeeze(0) if k.dim() == 4 else k
        v_pool = v.squeeze(0) if v.dim() == 4 else v
        chunk_offsets = torch.arange(chunk_size, device=q.device).view(1, 1, 1, 1, chunk_size)
        head_indices_template = torch.arange(num_kv_heads, device=q.device).view(1, 1, num_kv_heads, 1, 1)

        def run_slice_forward(
            q_slice, weights_slice, indices_slice,
            k_pool_arg, v_pool_arg,
            chunk_offsets_arg, head_indices_arg,
            sm_scale_arg, sm_n_arg, chunk_size_arg, num_kv_groups_arg
        ):
            curr_step = q_slice.shape[1]

            token_indices = indices_slice.unsqueeze(-1) * chunk_size_arg + chunk_offsets_arg
            max_token_idx = k_pool_arg.shape[0] - 1
            token_indices = token_indices.clamp(max=max_token_idx)

            head_indices = head_indices_arg.expand(N, curr_step, num_kv_heads, topk, chunk_size_arg)

            k_chunks = k_pool_arg[token_indices, head_indices, :]
            v_chunks = v_pool_arg[token_indices, head_indices, :]

            q_gqa = q_slice.view(N, curr_step, num_kv_heads, num_kv_groups_arg, D)
            scores = torch.einsum('blhgd,blhksd->blhgks', q_gqa, k_chunks)
            scores = scores * sm_scale_arg

            if sm_n_arg > 0:
                scores_max = scores.max(dim=-1, keepdim=True)[0]
                scores_exp = (scores - scores_max).exp()
                denom = scores_exp.sum(dim=-1, keepdim=True) + sm_n_arg * (-scores_max).exp()
                attn_probs = scores_exp / denom
            else:
                attn_probs = F.softmax(scores, dim=-1)

            weights_expanded = weights_slice.unsqueeze(3).unsqueeze(-1)
            attn_probs = attn_probs * weights_expanded
            attn_probs = attn_probs.to(v_chunks.dtype)

            context_slice = torch.einsum('blhgks,blhksd->blhgd', attn_probs, v_chunks)
            context_slice = context_slice.reshape(N, curr_step, H, D)
            return context_slice

        slice_step = 256
        output_list = []
        for i in range(0, L, slice_step):
            end_idx = min(i + slice_step, L)

            out_s = checkpoint(
                run_slice_forward,
                q[:, i:end_idx],
                weights[:, i:end_idx],
                indices[:, i:end_idx],
                k_pool,
                v_pool,
                chunk_offsets,
                head_indices_template,
                sm_scale,
                self.sm_n,
                chunk_size,
                num_kv_groups,
                use_reentrant=False
            )
            output_list.append(out_s)

        return torch.cat(output_list, dim=1)


class HSALayer(nn.Module):
    """Combined HSA layer: retrieval + attention."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.retrieval = VisualRetrievalLayer(config, layer_idx)
        self.attention = VisualHSAAttention(config, layer_idx)
        self.num_kv_heads = config.num_key_value_heads
        self.use_gradient_checkpointing = getattr(config, 'use_gradient_checkpointing', False)

    def _expand_chunk_memory_for_beam(
        self,
        chunk_memory: VisualChunkMemory,
        target_batch_size: int
    ) -> VisualChunkMemory:
        """Expand chunk memory for beam search."""
        lmk_embs = chunk_memory.lmk_embs.expand(
            target_batch_size, -1, -1, -1
        ).contiguous()

        mem_k = chunk_memory.mem_k.expand(
            target_batch_size, -1, -1, -1
        ).contiguous()

        mem_v = chunk_memory.mem_v.expand(
            target_batch_size, -1, -1, -1
        ).contiguous()

        valid_mask = None
        if chunk_memory.valid_chunk_mask is not None:
            valid_mask = chunk_memory.valid_chunk_mask.expand(
                target_batch_size, -1
            ).contiguous()

        return VisualChunkMemory(
            mem_k=mem_k,
            mem_v=mem_v,
            lmk_embs=lmk_embs,
            num_chunks=chunk_memory.num_chunks,
            chunk_size=chunk_memory.chunk_size,
            chunk_to_image=chunk_memory.chunk_to_image,
            valid_chunk_mask=valid_mask,
        )

    def forward(self, hidden_states, chunk_memory, use_triton=None):
        current_batch_size = hidden_states.shape[0]
        memory_batch_size = chunk_memory.lmk_embs.shape[0]

        if current_batch_size != memory_batch_size:
            if self.training:
                raise RuntimeError(
                    f"Batch size mismatch in training mode: "
                    f"hidden_states={current_batch_size}, "
                    f"chunk_memory={memory_batch_size}. "
                    f"This will break gradient flow!"
                )
            else:
                chunk_memory = self._expand_chunk_memory_for_beam(
                    chunk_memory, current_batch_size
                )

        if self.use_gradient_checkpointing and self.training:
            def combined_hsa_forward(
                h_states,
                lmk_embs, mem_k, mem_v,
                num_chunks, valid_mask, chunk_img_ids
            ):
                temp_mem_retrieval = VisualChunkMemory(
                    mem_k=None, mem_v=None,
                    lmk_embs=lmk_embs,
                    num_chunks=num_chunks,
                    chunk_size=self.retrieval.chunk_size,
                    chunk_to_image=chunk_img_ids,
                    valid_chunk_mask=valid_mask
                )

                weights, indices = self.retrieval(
                    h_states, temp_mem_retrieval, self.num_kv_heads
                )

                temp_mem_attention = VisualChunkMemory(
                    mem_k=mem_k, mem_v=mem_v,
                    lmk_embs=None, num_chunks=0,
                    chunk_size=self.attention.chunk_size,
                    chunk_to_image=None, valid_chunk_mask=None
                )

                return self.attention(
                    h_states, temp_mem_attention,
                    weights, indices, use_triton
                )

            from torch.utils.checkpoint import checkpoint
            hidden_states = checkpoint(
                combined_hsa_forward,
                hidden_states,
                chunk_memory.lmk_embs,
                chunk_memory.mem_k,
                chunk_memory.mem_v,
                chunk_memory.num_chunks,
                chunk_memory.valid_chunk_mask,
                chunk_memory.chunk_to_image,
                use_reentrant=False
            )
        else:
            weights, indices = self.retrieval(
                hidden_states, chunk_memory, self.num_kv_heads
            )
            hidden_states = self.attention(
                hidden_states, chunk_memory, weights, indices, use_triton
            )

        return hidden_states


class HSAInjectedDecoderLayer(nn.Module):
    """Wrapper layer that injects HSA into existing decoder layer."""

    def __init__(self, original_layer, hsa_layer, layer_idx, debug=True):
        super().__init__()
        self.original_layer = original_layer
        self.debug = debug

        if hsa_layer is not None:
            self.hsa_layer = hsa_layer
            if self.debug:
                self.hsa_layer.register_full_backward_hook(self._hsa_backward_hook)
        else:
            self.hsa_layer = None

        self.layer_idx = layer_idx

        self._hsa_call_count = 0
        self._hsa_skip_count = 0

        if self.debug:
            self._debug_log = open(f"hsa_layer_{layer_idx}_debug.log", "w", buffering=1)
        else:
            self._debug_log = None

        for attr in ['self_attn', 'mlp', 'input_layernorm', 'post_attention_layernorm']:
            if hasattr(original_layer, attr):
                setattr(self, attr, getattr(original_layer, attr))

    def _log(self, msg):
        """Write to logger and file."""
        if not self.debug: return

        logger.info(msg)
        if self._debug_log:
            self._debug_log.write(f"{msg}\n")
            self._debug_log.flush()

    def _hsa_backward_hook(self, module, grad_input, grad_output):
        """Log gradient information after backward pass."""
        if not self.training or not self.debug:
            return

        if torch.rand(1).item() < 0.1:
            self._log(f"HSA Layer {self.layer_idx} Full Backward Finished")

            qp = self.hsa_layer.retrieval.query_proj.weight
            if qp.grad is not None:
                self._log(f"   retrieval.query_proj grad detected! Norm: {qp.grad.norm().item():.4f}")
            else:
                self._log(f"   retrieval.query_proj grad is STILL None")

            qp_attn = self.hsa_layer.attention.q_proj.weight
            if qp_attn.grad is not None:
                self._log(f"   attention.q_proj grad detected! Norm: {qp_attn.grad.norm().item():.4f}")

    def forward(self, hidden_states, *args, **kwargs):
        chunk_memory = kwargs.pop('chunk_memory', None)
        use_triton = kwargs.pop('use_triton', None)

        original_outputs = self.original_layer(hidden_states, *args, **kwargs)

        if isinstance(original_outputs, tuple):
            hidden_states = original_outputs[0]
            extra_outputs = original_outputs[1:]
        else:
            hidden_states = original_outputs
            extra_outputs = ()

        if chunk_memory is not None and self.hsa_layer is not None:
            self._hsa_call_count += 1
            should_log = self.debug and (self._hsa_call_count <= 2 or self._hsa_call_count % 100 == 0)

            if should_log:
                self._log(
                    f"Layer {self.layer_idx} HSA [call #{self._hsa_call_count}]: "
                    f"mode={'train' if self.training else 'eval'}, "
                    f"requires_grad={hidden_states.requires_grad}, "
                    f"num_chunks={chunk_memory.num_chunks}, "
                    f"shape={hidden_states.shape}"
                )

            try:
                hidden_states = self.hsa_layer(hidden_states, chunk_memory, use_triton)

                if should_log:
                    self._log(f"Layer {self.layer_idx} HSA completed")
                    self._log(f"   Output grad_fn: {hidden_states.grad_fn}")

            except Exception as e:
                self._log(f"Layer {self.layer_idx} HSA failed: {e}")
                if self.debug and self._debug_log:
                    import traceback
                    traceback.print_exc(file=self._debug_log)
                raise

        else:
            self._hsa_skip_count += 1
            if self.debug and self._hsa_skip_count <= 5:
                reason = "chunk_memory is None" if chunk_memory is None else "hsa_layer is None"
                self._log(f"Layer {self.layer_idx} [skip #{self._hsa_skip_count}]: {reason}")

        if extra_outputs:
            return (hidden_states,) + extra_outputs
        else:
            return hidden_states

    def __del__(self):
        """Close log file."""
        if hasattr(self, '_debug_log') and self._debug_log is not None:
            self._debug_log.close()


class ChunkMemoryGenerator(nn.Module):
    """Independent module for generating chunk memory from visual embeddings."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.chunk_spatial_size = config.chunk_spatial_size
        self.chunk_size = config.chunk_size
        self.retrieval_dim = config.retrieval_dim
        self.num_retrieval_heads = config.num_retrieval_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_attention_heads = config.num_attention_heads
        self.head_dim = config.out_hidden_size // self.num_attention_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.hidden_size = config.out_hidden_size

        self.lmk_norm = nn.LayerNorm(self.hidden_size, eps=1e-6)
        self.lmk_proj = nn.Linear(self.hidden_size, self.retrieval_dim, bias=False)
        self.proj_k = nn.Linear(self.hidden_size, self.kv_dim, bias=False)
        self.proj_v = nn.Linear(self.hidden_size, self.kv_dim, bias=False)

        self.enable_k_norm = getattr(config, 'enable_qk_norm', True)
        if self.enable_k_norm:
            self.k_norm = RMSNorm(self.head_dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        std = self.config.initializer_range
        self.lmk_proj.weight.data.normal_(mean=0.0, std=std)
        self.proj_k.weight.data.normal_(mean=0.0, std=std)
        self.proj_v.weight.data.normal_(mean=0.0, std=std)

    def forward(
        self,
        visual_embeds: torch.Tensor,
        grid_thw: torch.Tensor,
        spatial_merge_size: int
    ) -> Optional[VisualChunkMemory]:
        """Generate chunk memory from visual embeddings."""
        device = visual_embeds.device
        dtype = visual_embeds.dtype
        merge_size = spatial_merge_size
        cs = self.chunk_spatial_size

        tokens_per_image = []
        for thw in grid_thw:
            t, h, w = thw.tolist()
            h_merged = h // merge_size
            w_merged = w // merge_size
            tokens_per_image.append(t * h_merged * w_merged)

        image_embeds_list = torch.split(visual_embeds, tokens_per_image)

        all_chunks = []
        all_landmarks = []
        all_valid_masks = []
        chunk_to_image = []

        for img_idx, (embeds, thw) in enumerate(zip(image_embeds_list, grid_thw)):
            t = thw[0].item()
            h = thw[1].item() // merge_size
            w = thw[2].item() // merge_size

            try:
                embeds_grid = embeds.view(t, h, w, -1)
            except RuntimeError:
                logger.warning(f"Image {img_idx} shape mismatch, skipping")
                continue

            pad_h = (cs - h % cs) % cs
            pad_w = (cs - w % cs) % cs

            if pad_h > 0 or pad_w > 0:
                embeds_grid = embeds_grid.permute(0, 3, 1, 2)
                embeds_grid = F.pad(embeds_grid, (0, pad_w, 0, pad_h), mode='replicate')
                embeds_grid = embeds_grid.permute(0, 2, 3, 1)

            h_padded = h + pad_h
            w_padded = w + pad_w

            valid_mask = torch.ones(t, h_padded, w_padded, device=device, dtype=torch.bool)
            if pad_h > 0:
                valid_mask[:, h:, :] = False
            if pad_w > 0:
                valid_mask[:, :, w:] = False

            h_grid = h_padded // cs
            w_grid = w_padded // cs

            chunks = embeds_grid.view(t, h_grid, cs, w_grid, cs, -1)
            chunks = chunks.permute(0, 1, 3, 2, 4, 5).contiguous()
            chunks = chunks.view(-1, cs * cs, chunks.shape[-1])

            valid_chunks = valid_mask.view(t, h_grid, cs, w_grid, cs)
            valid_chunks = valid_chunks.permute(0, 1, 3, 2, 4).contiguous()
            valid_chunks = valid_chunks.view(-1, cs * cs)

            valid_counts = valid_chunks.sum(dim=1, keepdim=True).clamp(min=1)
            chunk_sums = (chunks * valid_chunks.unsqueeze(-1)).sum(dim=1)
            landmarks = chunk_sums / valid_counts

            chunk_valid_mask = (valid_counts.squeeze(-1) >= (cs * cs * 0.5))

            all_chunks.append(chunks)
            all_landmarks.append(landmarks)
            all_valid_masks.append(chunk_valid_mask)
            chunk_to_image.extend([img_idx] * chunks.shape[0])

        if not all_chunks:
            return None

        chunks_cat = torch.cat(all_chunks, dim=0)
        landmarks_cat = torch.cat(all_landmarks, dim=0)
        valid_mask_cat = torch.cat(all_valid_masks, dim=0)
        chunk_to_image = torch.tensor(chunk_to_image, device=device, dtype=torch.long)

        num_chunks = chunks_cat.shape[0]

        lmk_embs = self.lmk_proj(self.lmk_norm(landmarks_cat))
        lmk_embs = rearrange(lmk_embs, 'C (h d) -> C h d', h=self.num_retrieval_heads)

        chunk_k = self.proj_k(chunks_cat)
        chunk_v = self.proj_v(chunks_cat)

        chunk_k = rearrange(chunk_k, 'C S (h d) -> C S h d', h=self.num_kv_heads)
        chunk_v = rearrange(chunk_v, 'C S (h d) -> C S h d', h=self.num_kv_heads)

        if self.enable_k_norm:
            chunk_k = self.k_norm(chunk_k)

        mem_k = rearrange(chunk_k, 'C S h d -> 1 (C S) h d').contiguous()
        mem_v = rearrange(chunk_v, 'C S h d -> 1 (C S) h d').contiguous()
        lmk_embs = lmk_embs.unsqueeze(0).contiguous()
        valid_mask_cat = valid_mask_cat.unsqueeze(0).contiguous()

        return VisualChunkMemory(
            mem_k=mem_k,
            mem_v=mem_v,
            lmk_embs=lmk_embs,
            num_chunks=num_chunks,
            chunk_size=self.chunk_size,
            chunk_to_image=chunk_to_image,
            valid_chunk_mask=valid_mask_cat,
        )


class Qwen3VLHSAPreTrainedModel(PreTrainedModel):
    """Base class for Qwen3-VL-HSA models."""
    config_class = None
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3VLVisionBlock", "Qwen3VLTextDecoderLayer", "HSALayer", "HSAInjectedDecoderLayer"]
    _skip_keys_device_placement = "past_key_values"

    def _init_weights(self, module):
        std = 0.02
        if hasattr(self.config, 'text_config'):
            std = self.config.text_config.initializer_range

        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)


class Qwen3VLHSAForConditionalGeneration(Qwen3VLHSAPreTrainedModel):
    """Qwen3-VL with HSA using layer injection."""

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.enable_hsa = config.enable_hsa

        self.model = None
        self.lm_head = None
        self._base_model = None

        self.chunk_memory_generator = None

        self._chunk_memory_cache = None

        self.post_init()

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *args, **kwargs):
        """Load with layer injection for HSA."""
        debug = kwargs.pop('debug', True)

        hsa_kwargs = {
            'enable_hsa': kwargs.pop('enable_hsa', True),
            'chunk_spatial_size': kwargs.pop('chunk_spatial_size', 8),
            'chunk_topk': kwargs.pop('chunk_topk', 8),
            'retrieval_dim': kwargs.pop('retrieval_dim', 512),
            'num_retrieval_heads': kwargs.pop('num_retrieval_heads', 1),
            'hsa_layer_indices': kwargs.pop('hsa_layer_indices', [8, 16, 24]),
            'enable_softmax1': kwargs.pop('enable_softmax1', False),
            'enable_qk_norm': kwargs.pop('enable_qk_norm', True),
            'enable_lmk_norm': kwargs.pop('enable_lmk_norm', True),
            'prefer_triton': kwargs.pop('prefer_triton', False),
            'enable_gumbel_noise': kwargs.pop('enable_gumbel_noise', True),
            'enable_softmax': kwargs.pop('enable_softmax', False),
        }

        if 'torch_dtype' in kwargs:
            kwargs['dtype'] = kwargs.pop('torch_dtype')

        base_model = None
        model_classes = []

        try:
            from transformers import Qwen3VLForConditionalGeneration
            model_classes.append(('Qwen3VL', Qwen3VLForConditionalGeneration))
        except ImportError:
            pass

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration
            model_classes.append(('Qwen2.5-VL', Qwen2_5_VLForConditionalGeneration))
        except ImportError:
            pass

        for name, model_class in model_classes:
            try:
                logger.info(f"Loading model as {name}...")
                base_model = model_class.from_pretrained(
                    pretrained_model_name_or_path,
                    *args,
                    trust_remote_code=True,
                    **kwargs
                )
                logger.info(f"Successfully loaded as {name}")
                break
            except Exception as e:
                logger.warning(f"Could not load as {name}: {e}")
                continue

        if base_model is None:
            raise RuntimeError(
                f"Failed to load {pretrained_model_name_or_path}. "
                "Ensure transformers >= 4.57.0"
            )

        try:
            from .configuration import Qwen3VLHSAConfig
        except ImportError:
            logger.error("Could not import Qwen3VLHSAConfig.")
            raise

        base_config = base_model.config
        vision_config_dict = (
            base_config.vision_config.to_dict()
            if hasattr(base_config.vision_config, 'to_dict')
            else vars(base_config.vision_config)
        )
        text_config_dict = (
            base_config.text_config.to_dict()
            if hasattr(base_config.text_config, 'to_dict')
            else vars(base_config.text_config)
        )

        if hsa_kwargs['enable_hsa']:
            vision_config_dict['num_kv_heads'] = text_config_dict['num_key_value_heads']
            vision_config_dict['num_attention_heads'] = text_config_dict['num_attention_heads']
            vision_config_dict['head_dim'] = text_config_dict.get(
                'head_dim',
                text_config_dict['hidden_size'] // text_config_dict['num_attention_heads']
            )

        config = Qwen3VLHSAConfig(
            vision_config=vision_config_dict,
            text_config=text_config_dict,
            **hsa_kwargs,
        )

        model = cls(config)
        model._base_model = base_model
        model.model = base_model.model
        model.lm_head = base_model.lm_head

        if config.enable_hsa:
            vision_device = next(model.model.visual.parameters()).device
            merger_dtype = next(model.model.visual.merger.parameters()).dtype

            logger.info("="*60)
            logger.info(f"HSA Integration Starting (debug={debug})")
            logger.info("="*60)

            model.chunk_memory_generator = ChunkMemoryGenerator(
                config.vision_config
            ).to(device=vision_device, dtype=merger_dtype)

            logger.info(f"Created ChunkMemoryGenerator with {sum(p.numel() for p in model.chunk_memory_generator.parameters())} parameters")

            layers = model.model.language_model.layers

            for idx in config.hsa_layer_indices:
                if idx < len(layers):
                    target_layer_device = layers[idx].self_attn.q_proj.weight.device

                    hsa_module = HSALayer(
                        config.text_config,
                        layer_idx=idx
                    ).to(device=target_layer_device, dtype=merger_dtype)

                    logger.info(f"Created HSA module for layer {idx} with {sum(p.numel() for p in hsa_module.parameters())} parameters")

                    original_layer = layers[idx]
                    wrapped_layer = HSAInjectedDecoderLayer(
                        original_layer,
                        hsa_module,
                        idx,
                        debug=debug
                    )

                    layers[idx] = wrapped_layer

                    logger.info(f"Injected HSA into Layer {idx}")

                    if debug:
                        hsa_params = [name for name, _ in wrapped_layer.named_parameters() if 'hsa' in name.lower() or 'retrieval' in name.lower()]
                        logger.info(f"   Found {len(hsa_params)} HSA parameters in wrapped layer")

            logger.info("="*60)

            total_params = sum(p.numel() for p in model.parameters())
            hsa_params = sum(p.numel() for p in model.parameters() if any('hsa' in n.lower() or 'retrieval' in n.lower() for n, _ in model.named_parameters()))
            logger.info(f"Total model parameters: {total_params:,}")
            logger.info(f"HSA-related parameters: {hsa_params:,}")

        return model

    @property
    def visual(self):
        return self.model.visual

    @property
    def language_model(self):
        return self.model.language_model

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.language_model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor
    ):
        """Get image features from base model."""
        return self._base_model.get_image_features(pixel_values, image_grid_thw)

    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor
    ):
        """Get video features from base model."""
        return self._base_model.get_video_features(pixel_values_videos, video_grid_thw)

    def generate_chunk_memory_from_features(
        self,
        vision_output,
        grid_thw: torch.LongTensor
    ) -> Optional[VisualChunkMemory]:
        """Generate chunk memory from vision output."""
        if not self.enable_hsa or self.chunk_memory_generator is None:
            return None

        if isinstance(vision_output, tuple):
            pooler_output = vision_output[0]
        else:
            pooler_output = vision_output.pooler_output

        if isinstance(pooler_output, (list, tuple)):
            pooler_output = torch.cat(pooler_output, dim=0)

        spatial_merge_size = self.visual.spatial_merge_size
        chunk_memory = self.chunk_memory_generator(
            pooler_output,
            grid_thw,
            spatial_merge_size
        )

        return chunk_memory

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if inputs_embeds is not None:
            target_device = inputs_embeds.device
        elif input_ids is not None:
            target_device = input_ids.device
        else:
            target_device = next(self.model.language_model.parameters()).device

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds = inputs_embeds.to(target_device)

        chunk_memory = None
        deepstack_visual_embeds = None
        visual_pos_masks = None

        if pixel_values is not None:
            image_outputs = self.get_image_features(pixel_values, image_grid_thw)

            if isinstance(image_outputs, tuple):
                image_embeds = image_outputs[0]
                deepstack_image_embeds = image_outputs[1] if len(image_outputs) > 1 else None
            else:
                image_embeds = image_outputs.pooler_output
                deepstack_image_embeds = getattr(image_outputs, 'deepstack_features', None)

            if isinstance(image_embeds, (list, tuple)):
                image_embeds_cat = torch.cat(image_embeds, dim=0)
            else:
                image_embeds_cat = image_embeds

            image_embeds_cat = image_embeds_cat.to(device=target_device, dtype=inputs_embeds.dtype)
            image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)

            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds_cat)

            if deepstack_image_embeds is not None:
                deepstack_visual_embeds = [
                    feat.to(device=target_device, dtype=inputs_embeds.dtype)
                    for feat in deepstack_image_embeds
                ]
                visual_pos_masks = image_mask[..., 0]

            if self.enable_hsa:
                chunk_memory = self.generate_chunk_memory_from_features(
                    image_outputs,
                    image_grid_thw
                )
                if chunk_memory is not None:
                    chunk_memory = chunk_memory.to(device=target_device, dtype=inputs_embeds.dtype)

        if pixel_values_videos is not None:
            video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw)

            if isinstance(video_outputs, tuple):
                video_embeds = video_outputs[0]
                deepstack_video_embeds = video_outputs[1] if len(video_outputs) > 1 else None
            else:
                video_embeds = video_outputs.pooler_output
                deepstack_video_embeds = getattr(video_outputs, 'deepstack_features', None)

            if isinstance(video_embeds, (list, tuple)):
                video_embeds_cat = torch.cat(video_embeds, dim=0)
            else:
                video_embeds_cat = video_embeds

            video_embeds_cat = video_embeds_cat.to(device=target_device, dtype=inputs_embeds.dtype)
            video_mask = (input_ids == self.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)

            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds_cat)

            if deepstack_video_embeds is not None:
                if deepstack_visual_embeds is None:
                    deepstack_visual_embeds = [
                        feat.to(device=target_device, dtype=inputs_embeds.dtype)
                        for feat in deepstack_video_embeds
                    ]
                    visual_pos_masks = video_mask[..., 0]
                else:
                    image_mask_flat = visual_pos_masks
                    video_mask_flat = video_mask[..., 0]
                    visual_pos_masks = image_mask_flat | video_mask_flat

                    merged_features = []
                    for layer_idx, (img_feat, vid_feat) in enumerate(zip(deepstack_visual_embeds, deepstack_video_embeds)):
                        img_feat = img_feat.to(device=target_device, dtype=inputs_embeds.dtype)
                        vid_feat = vid_feat.to(device=target_device, dtype=inputs_embeds.dtype)

                        joint_feat = torch.zeros(
                            visual_pos_masks.sum(),
                            img_feat.shape[-1],
                            device=target_device,
                            dtype=inputs_embeds.dtype
                        )

                        image_indices = image_mask_flat[visual_pos_masks]
                        video_indices = video_mask_flat[visual_pos_masks]

                        joint_feat[image_indices, :] = img_feat
                        joint_feat[video_indices, :] = vid_feat

                        merged_features.append(joint_feat)

                    deepstack_visual_embeds = merged_features

            if self.enable_hsa:
                vid_chunk_memory = self.generate_chunk_memory_from_features(
                    video_outputs,
                    video_grid_thw
                )

                if vid_chunk_memory is not None:
                    vid_chunk_memory = vid_chunk_memory.to(device=target_device, dtype=inputs_embeds.dtype)

                    if chunk_memory is None:
                        chunk_memory = vid_chunk_memory
                    else:
                        chunk_memory = VisualChunkMemory.merge(chunk_memory, vid_chunk_memory)

        if position_ids is None:
            past_len = 0 if past_key_values is None else past_key_values.get_seq_length()
            if self.model.rope_deltas is None or past_len == 0:
                position_ids, rope_deltas = self.model.get_rope_index(
                    input_ids, image_grid_thw, video_grid_thw, attention_mask
                )
                self.model.rope_deltas = rope_deltas
            else:
                batch_size, seq_length = inputs_embeds.shape[:2]
                delta = (past_len + self.model.rope_deltas).to(target_device)
                position_ids = torch.arange(seq_length, device=target_device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:
                    delta = delta.repeat_interleave(batch_size // delta.shape[0], dim=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.model.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            chunk_memory=chunk_memory,
        )

        hidden_states = outputs.last_hidden_state if return_dict else outputs[0]
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return Qwen3VLHSACausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions if output_attentions else None,
            rope_deltas=self.model.rope_deltas,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        is_first_iteration=False,
        **kwargs,
    ):
        """Prepare inputs for generation with chunk memory caching."""
        if is_first_iteration or (past_key_values is None and pixel_values is not None):
            if pixel_values is not None and self.enable_hsa:
                image_outputs = self.get_image_features(pixel_values, image_grid_thw)
                chunk_memory = self.generate_chunk_memory_from_features(
                    image_outputs,
                    image_grid_thw
                )
                self._chunk_memory_cache = chunk_memory

            if pixel_values_videos is not None and self.enable_hsa:
                video_outputs = self.get_video_features(pixel_values_videos, video_grid_thw)
                vid_chunk_memory = self.generate_chunk_memory_from_features(
                    video_outputs,
                    video_grid_thw
                )
                if self._chunk_memory_cache is None:
                    self._chunk_memory_cache = vid_chunk_memory
                elif vid_chunk_memory is not None:
                    self._chunk_memory_cache = VisualChunkMemory.merge(
                        self._chunk_memory_cache, vid_chunk_memory
                    )

        model_inputs = self._base_model.prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )

        if self._chunk_memory_cache is not None:
            model_inputs['chunk_memory'] = self._chunk_memory_cache

        return model_inputs

    def _reset_generation_state(self):
        """Reset state for new generation."""
        self._chunk_memory_cache = None
        if hasattr(self.model, 'rope_deltas'):
            self.model.rope_deltas = None

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        """Generate with HSA support."""
        self._reset_generation_state()
        return self._base_model.generate(*args, **kwargs)


def load_qwen3_vl_hsa(
    model_path: str,
    enable_hsa: bool = True,
    chunk_spatial_size: int = 8,
    chunk_topk: int = 8,
    hsa_layer_indices: List[int] = None,
    prefer_triton: bool = False,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    debug: bool = True,
    **kwargs
) -> Qwen3VLHSAForConditionalGeneration:
    """Convenience function to load Qwen3-VL with HSA."""
    return Qwen3VLHSAForConditionalGeneration.from_pretrained(
        model_path,
        enable_hsa=enable_hsa,
        chunk_spatial_size=chunk_spatial_size,
        chunk_topk=chunk_topk,
        hsa_layer_indices=hsa_layer_indices or [8, 16, 24],
        prefer_triton=prefer_triton,
        device_map=device_map,
        dtype=torch_dtype,
        debug=debug,
        **kwargs
    )


__all__ = [
    'Qwen3VLHSAForConditionalGeneration',
    'ChunkMemoryGenerator',
    'VisualRetrievalLayer',
    'VisualHSAAttention',
    'HSALayer',
    'HSAInjectedDecoderLayer',
    'VisualChunkMemory',
    'load_qwen3_vl_hsa',
]