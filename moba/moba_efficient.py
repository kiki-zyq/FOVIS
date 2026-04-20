import torch
import torch.nn.functional as F

from flash_attn import flash_attn_varlen_func
from flash_attn.flash_attn_interface import (
    _flash_attn_varlen_forward,
    _flash_attn_varlen_backward,
)
from functools import lru_cache
from einops import rearrange


@lru_cache(maxsize=16)
def calc_chunks(cu_seqlen, moba_chunk_size):
    batch_sizes = cu_seqlen[1:] - cu_seqlen[:-1]
    batch_num_chunk = (batch_sizes + (moba_chunk_size - 1)) // moba_chunk_size
    cu_num_chunk = torch.ones(
        batch_num_chunk.numel() + 1,
        device=cu_seqlen.device,
        dtype=batch_num_chunk.dtype,
    )
    cu_num_chunk[1:] = batch_num_chunk.cumsum(dim=0)
    num_chunk = cu_num_chunk[-1]
    chunk_sizes = torch.full(
        (num_chunk + 1,), moba_chunk_size, dtype=torch.int32, device=cu_seqlen.device
    )
    chunk_sizes[0] = 0
    batch_last_chunk_size = batch_sizes - (batch_num_chunk - 1) * moba_chunk_size
    chunk_sizes[cu_num_chunk[1:]] = batch_last_chunk_size
    cu_chunk = chunk_sizes.cumsum(dim=-1, dtype=torch.int32)
    chunk_to_batch = torch.zeros(
        (num_chunk,), dtype=torch.int32, device=cu_seqlen.device
    )
    chunk_to_batch[cu_num_chunk[1:-1]] = 1
    chunk_to_batch = chunk_to_batch.cumsum(dim=0, dtype=torch.int32)

    chunk_to_remove = cu_num_chunk[1:] - 1
    chunk_to_remain = torch.ones(
        (num_chunk,), dtype=torch.bool, device=cu_seqlen.device
    )
    chunk_to_remain[chunk_to_remove] = False
    filtered_chunk_indices = chunk_to_remain.nonzero(as_tuple=True)[0]
    num_filtered_chunk = len(filtered_chunk_indices)

    return (
        cu_chunk,
        filtered_chunk_indices,
        num_filtered_chunk,
        chunk_to_batch,
    )


def calc_chunks_visual_aware(cu_seqlen, moba_chunk_size, visual_pos_mask=None):
    device = cu_seqlen.device

    if visual_pos_mask is None:
        cu_chunk, filtered_chunk_indices, num_filtered_chunk, chunk_to_batch = calc_chunks(
            cu_seqlen, moba_chunk_size
        )
        actual_sizes = (cu_chunk[1:] - cu_chunk[:-1]).to(torch.int32)
        return cu_chunk, filtered_chunk_indices, num_filtered_chunk, chunk_to_batch, actual_sizes

    batch_sizes = cu_seqlen[1:] - cu_seqlen[:-1]
    num_batches = batch_sizes.shape[0]

    all_batch_ids   = []
    all_chunk_sizes = []

    for b in range(num_batches):
        seq_len   = batch_sizes[b].item()
        seq_start = cu_seqlen[b].item()
        if seq_len == 0:
            continue

        mask_slice = visual_pos_mask[seq_start: seq_start + seq_len]

        is_boundary = torch.zeros(seq_len, dtype=torch.bool, device=device)
        is_boundary[0] = True
        if seq_len > 1:
            is_boundary[1:] = (mask_slice[1:] != mask_slice[:-1])

        seg_starts = is_boundary.nonzero(as_tuple=True)[0]
        seg_ends   = torch.cat([
            seg_starts[1:],
            torch.tensor([seq_len], device=device),
        ])

        for i in range(seg_starts.shape[0]):
            seg_s = seg_starts[i].item()
            seg_e = seg_ends[i].item()
            pos = seg_s
            while pos < seg_e:
                chunk_size = min(moba_chunk_size, seg_e - pos)
                all_batch_ids.append(b)
                all_chunk_sizes.append(chunk_size)
                pos += chunk_size

    num_chunks = len(all_chunk_sizes)

    chunk_to_batch = torch.tensor(all_batch_ids,   dtype=torch.int32, device=device)
    actual_sizes   = torch.tensor(all_chunk_sizes, dtype=torch.int32, device=device)

    cu_chunk = torch.zeros(num_chunks + 1, dtype=torch.int32, device=device)
    cu_chunk[1:] = actual_sizes.cumsum(0)

    keep_mask = torch.ones(num_chunks, dtype=torch.bool, device=device)
    for b in range(num_batches):
        if batch_sizes[b].item() == 0:
            continue
        batch_mask = (chunk_to_batch == b)
        if batch_mask.any():
            last_idx = batch_mask.nonzero(as_tuple=True)[0][-1]
            keep_mask[last_idx] = False

    filtered_chunk_indices = keep_mask.nonzero(as_tuple=True)[0]
    num_filtered_chunk     = filtered_chunk_indices.shape[0]

    return cu_chunk, filtered_chunk_indices, num_filtered_chunk, chunk_to_batch, actual_sizes


def _build_filtered_kv_indices_varlen(
    cu_chunk: torch.Tensor,
    filtered_chunk_indices: torch.Tensor,
    filtered_sizes: torch.Tensor,
    device: torch.device,
):
    num_filtered_chunk = filtered_sizes.shape[0]

    cu_filtered = torch.zeros(num_filtered_chunk + 1, dtype=torch.int32, device=device)
    cu_filtered[1:] = filtered_sizes.cumsum(0)

    chunk_idx_per_tok = torch.repeat_interleave(
        torch.arange(num_filtered_chunk, device=device, dtype=torch.int64),
        filtered_sizes.long(),
    )

    total_filtered_tokens = filtered_sizes.sum().item()
    global_pos            = torch.arange(total_filtered_tokens, device=device, dtype=torch.int64)
    cum_prev              = cu_filtered[:-1].long()[chunk_idx_per_tok]
    offset_within_chunk   = global_pos - cum_prev

    chunk_packed_starts = cu_chunk[filtered_chunk_indices].long()[chunk_idx_per_tok]
    flat_indices        = chunk_packed_starts + offset_within_chunk

    return flat_indices, chunk_idx_per_tok, cu_filtered


def _build_moba_kv_varlen(
    filtered_kv: torch.Tensor,    # [T, 2, num_kv_heads, D]
    filtered_sizes: torch.Tensor, # [V]
    cu_filtered: torch.Tensor,    # [V+1]
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
):
    num_filtered_chunk = filtered_sizes.shape[0]

    expert_sizes  = filtered_sizes.repeat_interleave(num_kv_heads)  # [V * num_kv_heads]
    total_moba_kv = expert_sizes.sum().item()
    n_experts     = expert_sizes.shape[0]

    expert_idx_per_out = torch.repeat_interleave(
        torch.arange(n_experts, device=device, dtype=torch.int64),
        expert_sizes.long(),
    )

    cum_expert_starts = torch.cat([
        torch.zeros(1, dtype=torch.int64, device=device),
        expert_sizes.long().cumsum(0)[:-1],
    ])
    out_pos           = torch.arange(total_moba_kv, device=device, dtype=torch.int64)
    offset_in_expert  = out_pos - cum_expert_starts[expert_idx_per_out]

    chunk_of_expert   = (expert_idx_per_out // num_kv_heads).long()
    kv_head_of_expert = (expert_idx_per_out  % num_kv_heads).long()

    source_token = cu_filtered[:-1].long()[chunk_of_expert] + offset_in_expert

    filtered_k = filtered_kv[:, 0]  # [T, num_kv_heads, D]
    filtered_v = filtered_kv[:, 1]

    moba_k = filtered_k[source_token, kv_head_of_expert, :]
    moba_v = filtered_v[source_token, kv_head_of_expert, :]

    # [N, 2, 1, D]: single kv head per expert, broadcast by flash_attn GQA
    moba_kv = torch.stack([moba_k, moba_v], dim=1).unsqueeze(2)

    return moba_kv, expert_sizes


def _compute_text_guided_chunk_importance(
    gate: torch.Tensor,
    visual_pos_mask_packed: torch.Tensor,
    gate_inf_mask: torch.Tensor,
):
    """Compute per-chunk importance scores [V, num_q_heads] from text queries' gate values.
    Returns None if there are no valid text-query–chunk pairs.
    """
    text_positions = ~visual_pos_mask_packed                        # [S]
    valid_text_mask = text_positions.unsqueeze(0) & ~gate_inf_mask  # [V, S]
    valid_counts = valid_text_mask.sum(dim=-1).float()              # [V]

    if (valid_counts == 0).all():
        return None

    masked_gate = gate.masked_fill(~valid_text_mask.unsqueeze(1), 0.0)  # [V, H, S]
    gate_sum = masked_gate.sum(dim=-1)                                   # [V, H]
    safe_counts = valid_counts.clamp(min=1.0).unsqueeze(-1)              # [V, 1]
    chunk_importance = gate_sum / safe_counts                            # [V, H]

    return chunk_importance


class MixedAttention(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        self_attn_cu_seqlen,
        moba_q,
        moba_kv,
        moba_cu_seqlen_q,
        moba_cu_seqlen_kv,
        max_seqlen,
        max_seqlen_k,
        moba_q_sh_indices,
    ):
        ctx.max_seqlen    = max_seqlen
        ctx.max_seqlen_k  = max_seqlen_k
        ctx.softmax_scale = softmax_scale = q.shape[-1] ** (-0.5)

        self_attn_out_sh, self_attn_lse_hs, _, _ = (
            _flash_attn_varlen_forward(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=self_attn_cu_seqlen,
                cu_seqlens_k=self_attn_cu_seqlen,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                softmax_scale=softmax_scale,
                causal=True,
                dropout_p=0.0,
            )
        )

        moba_attn_out, moba_attn_lse_hs, _, _ = _flash_attn_varlen_forward(
            q=moba_q,
            k=moba_kv[:, 0],
            v=moba_kv[:, 1],
            cu_seqlens_q=moba_cu_seqlen_q,
            cu_seqlens_k=moba_cu_seqlen_kv,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
            dropout_p=0.0,
        )

        self_attn_lse_sh = self_attn_lse_hs.t().contiguous()   # [S, num_q_heads]
        moba_attn_lse    = moba_attn_lse_hs.t().contiguous()   # [M, q_per_kv]

        output    = torch.zeros_like(q, dtype=torch.float32)
        output_2d = output.view(-1, q.shape[-1])

        # Online softmax merge
        max_lse_1d = self_attn_lse_sh.view(-1).clone()
        max_lse_1d = max_lse_1d.index_reduce(
            0, moba_q_sh_indices, moba_attn_lse.reshape(-1), "amax"
        )

        self_attn_lse_sh = self_attn_lse_sh - max_lse_1d.view_as(self_attn_lse_sh)
        moba_attn_lse    = (
            moba_attn_lse.reshape(-1)
            .sub(max_lse_1d.index_select(0, moba_q_sh_indices))
            .reshape_as(moba_attn_lse)
        )

        mixed_attn_se_sh = self_attn_lse_sh.exp()
        moba_attn_se     = moba_attn_lse.exp()

        mixed_attn_se_sh.view(-1).index_add_(
            0, moba_q_sh_indices, moba_attn_se.reshape(-1)
        )
        mixed_attn_lse_sh = mixed_attn_se_sh.log()

        factor = (self_attn_lse_sh - mixed_attn_lse_sh).exp()
        self_attn_out_sh = self_attn_out_sh * factor.unsqueeze(-1)
        output_2d += self_attn_out_sh.reshape_as(output_2d)

        mixed_attn_lse = (
            mixed_attn_lse_sh.view(-1)
            .index_select(0, moba_q_sh_indices)
            .view_as(moba_attn_lse)
        )
        factor        = (moba_attn_lse - mixed_attn_lse).exp()
        moba_attn_out = moba_attn_out * factor.unsqueeze(-1)
        output_2d.index_add_(
            0,
            moba_q_sh_indices,
            moba_attn_out.reshape(-1, q.shape[-1]),
        )

        output = output.to(q.dtype)
        mixed_attn_lse_sh = mixed_attn_lse_sh + max_lse_1d.view_as(mixed_attn_se_sh)

        ctx.save_for_backward(
            output,
            mixed_attn_lse_sh,
            q, k, v,
            self_attn_cu_seqlen,
            moba_q,
            moba_kv,
            moba_cu_seqlen_q,
            moba_cu_seqlen_kv,
            moba_q_sh_indices,
        )

        return output

    @staticmethod
    def backward(ctx, d_output):
        max_seqlen    = ctx.max_seqlen
        max_seqlen_k  = ctx.max_seqlen_k
        softmax_scale = ctx.softmax_scale

        (
            output,
            mixed_attn_vlse_sh,
            q, k, v,
            self_attn_cu_seqlen,
            moba_q,
            moba_kv,
            moba_cu_seqlen_q,
            moba_cu_seqlen_kv,
            moba_q_sh_indices,
        ) = ctx.saved_tensors

        d_output = d_output.contiguous()
        headdim  = q.shape[-1]
        q_per_kv = moba_q.shape[1]

        dq, dk, dv, _ = _flash_attn_varlen_backward(
            dout=d_output,
            q=q, k=k, v=v,
            out=output,
            softmax_lse=mixed_attn_vlse_sh.t().contiguous(),
            dq=None, dk=None, dv=None,
            cu_seqlens_q=self_attn_cu_seqlen,
            cu_seqlens_k=self_attn_cu_seqlen,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=softmax_scale,
            causal=True,
            dropout_p=0.0,
            window_size=(-1, -1),
            softcap=0.0,
            alibi_slopes=None,
            deterministic=True,
        )

        d_moba_output = (
            d_output.view(-1, headdim)
            .index_select(0, moba_q_sh_indices)
            .view(-1, q_per_kv, headdim)
        )
        moba_output = (
            output.view(-1, headdim)
            .index_select(0, moba_q_sh_indices)
            .view(-1, q_per_kv, headdim)
        )
        mixed_attn_vlse = (
            mixed_attn_vlse_sh.view(-1)
            .index_select(0, moba_q_sh_indices)
            .view(-1, q_per_kv)
            .t().contiguous()
        )

        dmq, dmk, dmv, _ = _flash_attn_varlen_backward(
            dout=d_moba_output,
            q=moba_q,
            k=moba_kv[:, 0],
            v=moba_kv[:, 1],
            out=moba_output,
            softmax_lse=mixed_attn_vlse,
            dq=None, dk=None, dv=None,
            cu_seqlens_q=moba_cu_seqlen_q,
            cu_seqlens_k=moba_cu_seqlen_kv,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
            dropout_p=0.0,
            window_size=(-1, -1),
            softcap=0.0,
            alibi_slopes=None,
            deterministic=True,
        )

        dmkv = torch.stack((dmk, dmv), dim=1)
        return dq, dk, dv, None, dmq, dmkv, None, None, None, None, None, None


def moba_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    moba_chunk_size: int,
    moba_topk: int,
    visual_pos_mask_packed: torch.Tensor = None,
    q_gate: torch.Tensor = None,
    k_gate: torch.Tensor = None,
    text_guide_alpha: float = 0.3,
) -> torch.Tensor:
    """MoBA attention with visual-aware chunking, GQA support, and text-guided visual query routing.

    Args:
        q:                      [seqlen, num_q_heads,  head_dim]  post-RoPE
        k/v:                    [seqlen, num_kv_heads, head_dim]  post-RoPE
        cu_seqlens:             Cumulative sequence lengths (flash-attn format).
        max_seqlen:             Maximum sequence length in the batch.
        moba_chunk_size:        Upper bound on chunk size.
        moba_topk:              Chunks each query attends to (including the causal tail chunk).
        visual_pos_mask_packed: [seqlen] bool, True = visual token. None = text-only.
        q_gate / k_gate:        Pre-RoPE query/key for gate computation. Falls back to post-RoPE.
        text_guide_alpha:       Mix ratio for text-guided visual routing.
                                gate = vis_gate * (1 - alpha) + text_bonus * alpha.  Default 0.3.
    """
    seqlen, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]

    assert num_q_heads % num_kv_heads == 0, (
        f"num_q_heads={num_q_heads} must be divisible by num_kv_heads={num_kv_heads}"
    )
    q_per_kv = num_q_heads // num_kv_heads

    kv = torch.stack((k, v), dim=1)   # [S, 2, num_kv_heads, D]

    (
        cu_chunk,
        filtered_chunk_indices,
        num_filtered_chunk,
        chunk_to_batch,
        actual_chunk_sizes,
    ) = calc_chunks_visual_aware(cu_seqlens, moba_chunk_size, visual_pos_mask_packed)

    moba_topk = min(moba_topk - 1, num_filtered_chunk)
    if moba_topk <= 0:
        return flash_attn_varlen_func(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True
        )

    self_attn_cu_seqlen = cu_chunk
    filtered_sizes = actual_chunk_sizes[filtered_chunk_indices]

    flat_filtered_indices, chunk_idx_per_tok, cu_filtered = _build_filtered_kv_indices_varlen(
        cu_chunk, filtered_chunk_indices, filtered_sizes, q.device
    )

    filtered_kv           = kv.index_select(0, flat_filtered_indices)  # [T, 2, num_kv_heads, D]
    total_filtered_tokens = int(filtered_sizes.sum().item())

    k_for_gate = (k_gate if k_gate is not None else k).float()
    q_for_gate = (q_gate if q_gate is not None else q).float()

    filtered_k_gate = k_for_gate.index_select(0, flat_filtered_indices)

    # Average pre-RoPE key per chunk per kv-head → semantic centroid [V, H_k, D]
    key_gate_weight = torch.zeros(
        num_filtered_chunk, num_kv_heads, head_dim,
        dtype=torch.float32, device=q.device,
    )
    key_gate_weight.view(num_filtered_chunk, -1).index_add_(
        0,
        chunk_idx_per_tok.long(),
        filtered_k_gate.view(total_filtered_tokens, -1),
    )
    key_gate_weight = key_gate_weight / filtered_sizes.view(-1, 1, 1).float()

    # Cosine similarity gate: gate[v, h, s] ∈ [-1, 1]
    key_gate_normed   = F.normalize(key_gate_weight, dim=-1)                 # [V, H_k, D]
    key_gate_expanded = key_gate_normed.repeat_interleave(q_per_kv, dim=1)   # [V, H_q, D]
    q_gate_normed     = F.normalize(q_for_gate, dim=-1)                      # [S, H_q, D]
    gate = torch.einsum("nhd,shd->nhs", key_gate_expanded, q_gate_normed)

    q = q.float().type_as(k)

    # Causal inf-mask: queries can only attend to chunks that end before them, within the same batch
    gate_seq_idx = torch.arange(0, seqlen, device=q.device, dtype=torch.int32)[None, :].expand(num_filtered_chunk, -1)
    chunk_end = cu_chunk[filtered_chunk_indices + 1]
    batch_end = cu_seqlens[chunk_to_batch[filtered_chunk_indices] + 1]
    gate_inf_mask = (gate_seq_idx < chunk_end[:, None]) | (gate_seq_idx >= batch_end[:, None])
    gate.masked_fill_(gate_inf_mask.unsqueeze(1), -float("inf"))

    # Text-guided visual routing: blend visual query gate with text-derived chunk importance
    if (
        visual_pos_mask_packed is not None
        and text_guide_alpha > 0.0
        and visual_pos_mask_packed.any()
        and (~visual_pos_mask_packed).any()
    ):
        chunk_importance = _compute_text_guided_chunk_importance(
            gate, visual_pos_mask_packed, gate_inf_mask,
        )
        if chunk_importance is not None:
            visual_positions = visual_pos_mask_packed
            vis_gate   = gate[:, :, visual_positions]
            valid_mask = ~vis_gate.isinf()
            bonus = chunk_importance.unsqueeze(-1) * text_guide_alpha
            gate[:, :, visual_positions] = vis_gate * (1 - text_guide_alpha) + bonus * valid_mask.float()

    # Top-k chunk selection
    _, gate_top_k_idx = torch.topk(gate, k=moba_topk, dim=0, largest=True, sorted=False)
    gate_mask         = torch.logical_not(gate.isinf())
    gate_idx_mask     = torch.zeros_like(gate_mask)
    gate_idx_mask.scatter_(0, gate_top_k_idx, True)
    gate_mask         = gate_mask & gate_idx_mask   # [V, num_q_heads, S]

    # Pack moba_q: expert active if any q_head in the kv_head group selected this chunk
    gate_mask_kv  = gate_mask.view(num_filtered_chunk, num_kv_heads, q_per_kv, seqlen)
    expert_active = gate_mask_kv.any(dim=2)         # [V, num_kv_heads, S]

    expert_active_flat          = expert_active.reshape(num_filtered_chunk * num_kv_heads, seqlen)
    act_expert_idx, act_seq_idx = expert_active_flat.nonzero(as_tuple=True)

    chunk_of_sel   = act_expert_idx // num_kv_heads
    kv_head_of_sel = act_expert_idx %  num_kv_heads

    q_head_start   = kv_head_of_sel * q_per_kv
    q_head_offsets = torch.arange(q_per_kv, device=q.device)
    q_head_indices = q_head_start[:, None] + q_head_offsets[None, :]   # [M, q_per_kv]

    moba_q = q[act_seq_idx[:, None], q_head_indices, :]                # [M, q_per_kv, D]

    moba_seqlen_q = expert_active_flat.sum(dim=-1)                     # [V * num_kv_heads]

    moba_q_sh_indices = (
        act_seq_idx[:, None] * num_q_heads + q_head_indices
    ).reshape(-1)

    q_zero_mask       = moba_seqlen_q == 0
    valid_expert_mask = ~q_zero_mask
    zero_expert_count = int(q_zero_mask.sum().item())

    moba_cu_seqlen_q = torch.cat([
        torch.tensor([0], device=q.device, dtype=moba_seqlen_q.dtype),
        moba_seqlen_q[valid_expert_mask].cumsum(0),
    ]).to(torch.int32)

    moba_kv_full, expert_sizes = _build_moba_kv_varlen(
        filtered_kv, filtered_sizes, cu_filtered, num_kv_heads, head_dim, q.device
    )

    if zero_expert_count > 0:
        expert_idx_all = torch.repeat_interleave(
            torch.arange(expert_sizes.shape[0], device=q.device, dtype=torch.int64),
            expert_sizes.long(),
        )
        keep_tok           = valid_expert_mask[expert_idx_all]
        moba_kv_full       = moba_kv_full[keep_tok]
        valid_expert_sizes = expert_sizes[valid_expert_mask]
    else:
        valid_expert_sizes = expert_sizes

    moba_cu_seqlen_kv = torch.zeros(
        valid_expert_sizes.shape[0] + 1, dtype=torch.int32, device=q.device
    )
    moba_cu_seqlen_kv[1:] = valid_expert_sizes.to(torch.int32).cumsum(0)

    max_seqlen_k = int(filtered_sizes.max().item()) if num_filtered_chunk > 0 else moba_chunk_size

    assert moba_cu_seqlen_kv.shape == moba_cu_seqlen_q.shape, (
        f"shape mismatch: moba_cu_seqlen_kv {moba_cu_seqlen_kv.shape} "
        f"!= moba_cu_seqlen_q {moba_cu_seqlen_q.shape}"
    )

    return MixedAttention.apply(
        q, k, v,
        self_attn_cu_seqlen,
        moba_q,
        moba_kv_full,
        moba_cu_seqlen_q,
        moba_cu_seqlen_kv,
        max_seqlen,
        max_seqlen_k,
        moba_q_sh_indices,
    )
