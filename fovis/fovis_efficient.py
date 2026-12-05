
import logging
import math
import torch
import torch.nn.functional as F

from flash_attn import flash_attn_varlen_func
from flash_attn.flash_attn_interface import (
    _flash_attn_varlen_forward,
    _flash_attn_varlen_backward,
)
from functools import lru_cache
from typing import Optional, List, Tuple, NamedTuple

logger = logging.getLogger(__name__)


def _flash_attn_varlen_forward_out_lse(**kwargs):
    result = _flash_attn_varlen_forward(**kwargs)
    if len(result) == 8:
        
        return result[4], result[5]
    if len(result) == 4:
        
        return result[0], result[1]
    raise RuntimeError(
        "Unsupported _flash_attn_varlen_forward return arity: "
        f"{len(result)}"
    )





_efficiency_stats_enabled = False
_efficiency_stats = {}


def reset_efficiency_stats() -> None:
    global _efficiency_stats
    _efficiency_stats = {
        "calls": 0,
        "tokens": 0,
        "chunks": 0,
        "configured_topk_sum": 0,
        "effective_remote_topk_sum": 0,
        "local_attention_pairs": 0,
        "routed_attention_pairs": 0,
        "dense_attention_pairs": 0,
        "local_attention_flops": 0,
        "routed_attention_flops": 0,
        "router_flops": 0,
        "dense_attention_flops": 0,
    }


def enable_efficiency_stats(reset: bool = True) -> None:
    global _efficiency_stats_enabled
    if reset or not _efficiency_stats:
        reset_efficiency_stats()
    _efficiency_stats_enabled = True


def disable_efficiency_stats() -> None:
    global _efficiency_stats_enabled
    _efficiency_stats_enabled = False


def get_efficiency_stats() -> dict:
    return dict(_efficiency_stats)


def _record_efficiency_stats(
    *,
    seqlen: int,
    num_chunks: int,
    configured_topk: int,
    effective_remote_topk: int,
    local_pairs: int,
    routed_pairs: int,
    dense_pairs: int,
    local_flops: int,
    routed_flops: int,
    router_flops: int,
    dense_flops: int,
) -> None:
    if not _efficiency_stats_enabled:
        return
    values = {
        "calls": 1,
        "tokens": seqlen,
        "chunks": num_chunks,
        "configured_topk_sum": configured_topk,
        "effective_remote_topk_sum": effective_remote_topk,
        "local_attention_pairs": local_pairs,
        "routed_attention_pairs": routed_pairs,
        "dense_attention_pairs": dense_pairs,
        "local_attention_flops": local_flops,
        "routed_attention_flops": routed_flops,
        "router_flops": router_flops,
        "dense_attention_flops": dense_flops,
    }
    for key, value in values.items():
        _efficiency_stats[key] += int(value)


class ChunkResult(NamedTuple):
    cu_chunk: torch.Tensor
    filtered_chunk_indices: torch.Tensor
    num_filtered_chunk: int
    chunk_to_batch: torch.Tensor
    actual_sizes: torch.Tensor
    chunk_token_indices: Optional[torch.Tensor] = None
    chunk_max_global_pos: Optional[torch.Tensor] = None




@lru_cache(maxsize=16)
def calc_chunks(cu_seqlen, fovis_chunk_size):
    batch_sizes = cu_seqlen[1:] - cu_seqlen[:-1]
    batch_num_chunk = (batch_sizes + (fovis_chunk_size - 1)) // fovis_chunk_size
    cu_num_chunk = torch.ones(
        batch_num_chunk.numel() + 1,
        device=cu_seqlen.device,
        dtype=batch_num_chunk.dtype,
    )
    cu_num_chunk[1:] = batch_num_chunk.cumsum(dim=0)
    num_chunk = cu_num_chunk[-1]
    chunk_sizes = torch.full(
        (num_chunk + 1,), fovis_chunk_size, dtype=torch.int32, device=cu_seqlen.device
    )
    chunk_sizes[0] = 0
    batch_last_chunk_size = batch_sizes - (batch_num_chunk - 1) * fovis_chunk_size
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
    return cu_chunk, filtered_chunk_indices, num_filtered_chunk, chunk_to_batch




def _chunk_visual_segment_2d(
    seg_len: int,
    fovis_chunk_size: int,
    visual_hw: Optional[Tuple[int, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    if visual_hw is None or seg_len == 0:
        n_chunks = (seg_len + fovis_chunk_size - 1) // fovis_chunk_size
        sizes = torch.full((n_chunks,), fovis_chunk_size, dtype=torch.int32, device=device)
        if seg_len % fovis_chunk_size != 0:
            sizes[-1] = seg_len % fovis_chunk_size
        return sizes, torch.arange(seg_len, dtype=torch.int64, device=device), False

    H, W = int(visual_hw[0]), int(visual_hw[1])
    if H * W != seg_len:
        logger.info(
            "[FOVIS 2D] H*W mismatch, fallback to 1D: H=%s W=%s H*W=%s seg_len=%s",
            H, W, H * W, seg_len,
        )
        n_chunks = (seg_len + fovis_chunk_size - 1) // fovis_chunk_size
        sizes = torch.full((n_chunks,), fovis_chunk_size, dtype=torch.int32, device=device)
        if seg_len % fovis_chunk_size != 0:
            sizes[-1] = seg_len % fovis_chunk_size
        return sizes, torch.arange(seg_len, dtype=torch.int64, device=device), False

    ratio = H / W
    block_h = max(1, min(H, int(round(math.sqrt(fovis_chunk_size * ratio)))))
    block_w = max(1, min(W, fovis_chunk_size // block_h))
    if block_h * block_w < fovis_chunk_size and block_h < H:
        block_h = min(H, fovis_chunk_size // max(block_w, 1))

    rows = torch.arange(H, device=device)
    cols = torch.arange(W, device=device)
    block_row_ids = rows // block_h
    block_col_ids = cols // block_w
    num_block_cols = int(block_col_ids[-1].item()) + 1

    token_block_id = (
        block_row_ids[:, None] * num_block_cols + block_col_ids[None, :]
    ).reshape(-1)
    sorted_order = token_block_id.argsort(stable=True)
    sorted_block_ids = token_block_id[sorted_order]
    _, counts = sorted_block_ids.unique_consecutive(return_counts=True)

    logger.info(
        "[FOVIS 2D] grid (%sx%s=%s), block (%sx%s=%s/%s), chunks=%s",
        H, W, H * W, block_h, block_w, block_h * block_w,
        fovis_chunk_size, counts.shape[0],
    )
    return counts.to(torch.int32), sorted_order.to(torch.int64), block_w < W




def _compute_chunk_max_global_pos(
    cu_chunk: torch.Tensor,
    actual_sizes: torch.Tensor,
    chunk_token_indices: Optional[torch.Tensor],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if chunk_token_indices is None:
        return None

    num_chunks = actual_sizes.shape[0]
    if num_chunks == 0:
        return torch.zeros(0, dtype=torch.int32, device=device)

    chunk_ids = torch.repeat_interleave(
        torch.arange(num_chunks, device=device, dtype=torch.int64),
        actual_sizes.long(),
    )

    chunk_max = torch.full((num_chunks,), -1, dtype=torch.int64, device=device)
    chunk_max.scatter_reduce_(
        0, chunk_ids, chunk_token_indices.long(), reduce="amax", include_self=True,
    )

    empty_mask = actual_sizes == 0
    if empty_mask.any():
        chunk_max[empty_mask] = -1
        logger.warning("[FOVIS] %s empty chunks detected in _compute_chunk_max_global_pos",
                       int(empty_mask.sum().item()))

    return chunk_max.to(torch.int32)




def calc_chunks_visual_aware(
    cu_seqlen: torch.Tensor,
    fovis_chunk_size: int,
    visual_pos_mask: Optional[torch.Tensor] = None,
    visual_grid_sizes: Optional[List[Tuple[int, ...]]] = None,
) -> ChunkResult:
    device = cu_seqlen.device

    if visual_pos_mask is None:
        cu_chunk, fci, nfc, c2b = calc_chunks(cu_seqlen, fovis_chunk_size)
        actual_sizes = (cu_chunk[1:] - cu_chunk[:-1]).to(torch.int32)
        return ChunkResult(cu_chunk, fci, nfc, c2b, actual_sizes, None, None)

    batch_sizes = cu_seqlen[1:] - cu_seqlen[:-1]
    num_batches = batch_sizes.shape[0]

    all_batch_ids: List[int] = []
    all_chunk_sizes: List[torch.Tensor] = []
    all_token_indices: List[torch.Tensor] = []
    visual_region_counter = 0

    for b in range(num_batches):
        seq_len = batch_sizes[b].item()
        seq_start = cu_seqlen[b].item()
        if seq_len == 0:
            continue

        mask_slice = visual_pos_mask[seq_start: seq_start + seq_len]

        is_boundary = torch.zeros(seq_len, dtype=torch.bool, device=device)
        is_boundary[0] = True
        if seq_len > 1:
            is_boundary[1:] = mask_slice[1:] != mask_slice[:-1]

        seg_starts = is_boundary.nonzero(as_tuple=True)[0]
        seg_ends = torch.cat([
            seg_starts[1:],
            torch.tensor([seq_len], device=device),
        ])

        i = 0
        while i < seg_starts.shape[0]:
            seg_s = seg_starts[i].item()
            seg_e = seg_ends[i].item()
            seg_len_i = seg_e - seg_s
            is_visual = bool(mask_slice[seg_s].item())

            if is_visual and visual_grid_sizes is not None:
                if visual_region_counter >= len(visual_grid_sizes):
                    logger.info("[FOVIS] missing grid for visual region %s", visual_region_counter)
                    grid = None
                else:
                    grid = visual_grid_sizes[visual_region_counter]

                
                
                
                
                
                
                
                if grid is not None and len(grid) == 3:
                    T_video, H_video, W_video = int(grid[0]), int(grid[1]), int(grid[2])
                    hw_2d = (H_video, W_video)

                    frame_seg_indices: List[int] = []
                    frames_collected = 0
                    j = i

                    while frames_collected < T_video and j < seg_starts.shape[0]:
                        js = seg_starts[j].item()
                        if bool(mask_slice[js].item()):
                            frame_seg_indices.append(j)
                            frames_collected += 1
                        j += 1

                    last_consumed_seg = j - 1
                    frame_seg_set = set(frame_seg_indices)

                    for jj in range(i, last_consumed_seg + 1):
                        js = seg_starts[jj].item()
                        je = seg_ends[jj].item()
                        jlen = je - js
                        if jlen == 0:
                            continue
                        if jj in frame_seg_set:
                            cs, li, _ = _chunk_visual_segment_2d(
                                jlen, fovis_chunk_size, hw_2d, device
                            )
                        else:
                            nc = (jlen + fovis_chunk_size - 1) // fovis_chunk_size
                            cs = torch.full(
                                (nc,), fovis_chunk_size, dtype=torch.int32, device=device
                            )
                            if jlen % fovis_chunk_size != 0:
                                cs[-1] = jlen % fovis_chunk_size
                            li = torch.arange(jlen, dtype=torch.int64, device=device)
                        all_batch_ids.extend([b] * cs.shape[0])
                        all_chunk_sizes.append(cs)
                        all_token_indices.append(seq_start + js + li)

                    visual_region_counter += 1
                    i = last_consumed_seg + 1
                    continue

                
                if grid is not None and len(grid) == 2:
                    visual_region_counter += 1
                    chunk_sizes_t, local_indices_t, _ = _chunk_visual_segment_2d(
                        seg_len_i, fovis_chunk_size, grid, device
                    )
                elif grid is None:
                    visual_region_counter += 1
                    chunk_sizes_t, local_indices_t, _ = _chunk_visual_segment_2d(
                        seg_len_i, fovis_chunk_size, None, device
                    )
                else:
                    visual_region_counter += 1
                    n_chunks = (seg_len_i + fovis_chunk_size - 1) // fovis_chunk_size
                    chunk_sizes_t = torch.full(
                        (n_chunks,), fovis_chunk_size, dtype=torch.int32, device=device
                    )
                    if seg_len_i % fovis_chunk_size != 0:
                        chunk_sizes_t[-1] = seg_len_i % fovis_chunk_size
                    local_indices_t = torch.arange(seg_len_i, dtype=torch.int64, device=device)

                n_chunks_seg = chunk_sizes_t.shape[0]
                all_batch_ids.extend([b] * n_chunks_seg)
                all_chunk_sizes.append(chunk_sizes_t)
                all_token_indices.append(seq_start + seg_s + local_indices_t)

            else:
                
                n_chunks = (seg_len_i + fovis_chunk_size - 1) // fovis_chunk_size
                chunk_sizes_t = torch.full(
                    (n_chunks,), fovis_chunk_size, dtype=torch.int32, device=device
                )
                if seg_len_i % fovis_chunk_size != 0:
                    chunk_sizes_t[-1] = seg_len_i % fovis_chunk_size
                local_indices_t = torch.arange(seg_len_i, dtype=torch.int64, device=device)
                n_chunks_seg = chunk_sizes_t.shape[0]
                all_batch_ids.extend([b] * n_chunks_seg)
                all_chunk_sizes.append(chunk_sizes_t)
                all_token_indices.append(seq_start + seg_s + local_indices_t)

            i += 1

    
    actual_sizes = (
        torch.cat(all_chunk_sizes)
        if all_chunk_sizes else torch.zeros(0, dtype=torch.int32, device=device)
    )
    num_chunks = actual_sizes.shape[0]
    chunk_to_batch = torch.tensor(all_batch_ids, dtype=torch.int32, device=device)

    cu_chunk = torch.zeros(num_chunks + 1, dtype=torch.int32, device=device)
    cu_chunk[1:] = actual_sizes.cumsum(0)

    keep_mask = torch.ones(num_chunks, dtype=torch.bool, device=device)
    for b_idx in range(num_batches):
        if batch_sizes[b_idx].item() == 0:
            continue
        batch_mask = chunk_to_batch == b_idx
        if batch_mask.any():
            keep_mask[batch_mask.nonzero(as_tuple=True)[0][-1]] = False

    filtered_chunk_indices = keep_mask.nonzero(as_tuple=True)[0]
    num_filtered_chunk = filtered_chunk_indices.shape[0]
    chunk_token_indices = torch.cat(all_token_indices) if all_token_indices else None

    chunk_max_global_pos = _compute_chunk_max_global_pos(
        cu_chunk, actual_sizes, chunk_token_indices, device,
    )

    return ChunkResult(
        cu_chunk=cu_chunk,
        filtered_chunk_indices=filtered_chunk_indices,
        num_filtered_chunk=num_filtered_chunk,
        chunk_to_batch=chunk_to_batch,
        actual_sizes=actual_sizes,
        chunk_token_indices=chunk_token_indices,
        chunk_max_global_pos=chunk_max_global_pos,
    )




def build_visual_grid_sizes(
    image_grid_thw: Optional[torch.Tensor] = None,
    video_grid_thw: Optional[torch.Tensor] = None,
    mm_token_type_ids: Optional[torch.Tensor] = None,
    image_token_id: int = 151655,
    video_token_id: int = 151656,
    spatial_merge_size: int = 2,
    input_ids: Optional[torch.Tensor] = None,
) -> Optional[List[Tuple[int, ...]]]:
    if image_grid_thw is None and video_grid_thw is None:
        return None

    image_grids = []
    if image_grid_thw is not None:
        for row in image_grid_thw:
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            h_m, w_m = h // spatial_merge_size, w // spatial_merge_size
            image_grids.append((h_m, w_m) if t == 1 else (t, h_m, w_m))

    video_grids = []
    if video_grid_thw is not None and video_grid_thw.shape[0] > 0:
        for row in video_grid_thw:
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            h_m, w_m = h // spatial_merge_size, w // spatial_merge_size
            video_grids.append((t, h_m, w_m))

    result: List[Tuple[int, ...]] = []
    img_idx, vid_idx = 0, 0
    video_frames_to_skip = 0

    if input_ids is not None:
        for row in range(input_ids.shape[0]):
            row_ids = input_ids[row]
            is_image = (row_ids == image_token_id)
            is_video = (row_ids == video_token_id)
            is_visual = is_image | is_video

            region_starts = torch.zeros_like(is_visual)
            region_starts[0] = is_visual[0]
            if row_ids.shape[0] > 1:
                region_starts[1:] = is_visual[1:] & ~is_visual[:-1]

            for pos in region_starts.nonzero(as_tuple=True)[0]:
                tok = row_ids[pos].item()
                if tok == image_token_id:
                    if img_idx < len(image_grids):
                        result.append(image_grids[img_idx])
                        img_idx += 1
                elif tok == video_token_id:
                    if video_frames_to_skip > 0:
                        video_frames_to_skip -= 1
                        continue
                    if vid_idx < len(video_grids):
                        entry = video_grids[vid_idx]
                        result.append(entry)
                        if len(entry) == 3:
                            video_frames_to_skip = entry[0] - 1
                        vid_idx += 1
    elif mm_token_type_ids is not None:
        
        for row in range(mm_token_type_ids.shape[0]):
            row_ids = mm_token_type_ids[row]
            prev_type = 0
            for tok_type in row_ids.tolist():
                if tok_type == 1 and prev_type != 1:
                    if img_idx < len(image_grids):
                        result.append(image_grids[img_idx])
                        img_idx += 1
                elif tok_type == 2 and prev_type != 2:
                    if video_frames_to_skip > 0:
                        video_frames_to_skip -= 1
                    elif vid_idx < len(video_grids):
                        entry = video_grids[vid_idx]
                        result.append(entry)
                        if len(entry) == 3:
                            video_frames_to_skip = entry[0] - 1
                        vid_idx += 1
                prev_type = tok_type
    else:
        result = image_grids + video_grids
        return result if result else None

    result.extend(image_grids[img_idx:])
    result.extend(video_grids[vid_idx:])
    return result if result else None




def _build_filtered_kv_indices_varlen(
    cu_chunk: torch.Tensor,
    filtered_chunk_indices: torch.Tensor,
    filtered_sizes: torch.Tensor,
    device: torch.device,
    chunk_token_indices: Optional[torch.Tensor] = None,
):
    num_filtered_chunk = filtered_sizes.shape[0]

    cu_filtered = torch.zeros(num_filtered_chunk + 1, dtype=torch.int32, device=device)
    cu_filtered[1:] = filtered_sizes.cumsum(0)

    chunk_idx_per_tok = torch.repeat_interleave(
        torch.arange(num_filtered_chunk, device=device, dtype=torch.int64),
        filtered_sizes.long(),
    )

    total_filtered_tokens = filtered_sizes.sum().item()
    global_pos = torch.arange(total_filtered_tokens, device=device, dtype=torch.int64)
    cum_prev = cu_filtered[:-1].long()[chunk_idx_per_tok]
    offset_within_chunk = global_pos - cum_prev

    chunk_packed_starts = cu_chunk[filtered_chunk_indices].long()[chunk_idx_per_tok]
    local_flat_indices = chunk_packed_starts + offset_within_chunk
    if chunk_token_indices is not None:
        flat_indices = chunk_token_indices[local_flat_indices]
    else:
        flat_indices = local_flat_indices

    return flat_indices, chunk_idx_per_tok, cu_filtered


def _build_fovis_kv_varlen(
    filtered_kv: torch.Tensor,
    filtered_sizes: torch.Tensor,
    cu_filtered: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
):
    num_filtered_chunk = filtered_sizes.shape[0]

    expert_sizes = filtered_sizes.repeat_interleave(num_kv_heads)
    total_fovis_kv = expert_sizes.sum().item()
    n_experts = expert_sizes.shape[0]

    expert_idx_per_out = torch.repeat_interleave(
        torch.arange(n_experts, device=device, dtype=torch.int64),
        expert_sizes.long(),
    )

    cum_expert_starts = torch.cat([
        torch.zeros(1, dtype=torch.int64, device=device),
        expert_sizes.long().cumsum(0)[:-1],
    ])
    out_pos = torch.arange(total_fovis_kv, device=device, dtype=torch.int64)
    offset_in_expert = out_pos - cum_expert_starts[expert_idx_per_out]

    chunk_of_expert = (expert_idx_per_out // num_kv_heads).long()
    kv_head_of_expert = (expert_idx_per_out % num_kv_heads).long()

    source_token = cu_filtered[:-1].long()[chunk_of_expert] + offset_in_expert

    filtered_k = filtered_kv[:, 0]
    filtered_v = filtered_kv[:, 1]

    fovis_k = filtered_k[source_token, kv_head_of_expert, :]
    fovis_v = filtered_v[source_token, kv_head_of_expert, :]

    fovis_kv = torch.stack([fovis_k, fovis_v], dim=1).unsqueeze(2)

    return fovis_kv, expert_sizes




class MixedAttention(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        local_q,
        local_k,
        local_v,
        self_attn_cu_seqlen,
        fovis_q,
        fovis_kv,
        fovis_cu_seqlen_q,
        fovis_cu_seqlen_kv,
        max_self_seqlen,
        max_fovis_seqlen_q,
        max_seqlen_k,
        fovis_q_sh_indices,
        local_q_sh_indices,
        seqlen,
    ):
        ctx.max_self_seqlen = int(max_self_seqlen)
        ctx.max_fovis_seqlen_q = int(max_fovis_seqlen_q)
        ctx.max_seqlen_k = int(max_seqlen_k)
        ctx.seqlen = int(seqlen)
        ctx.softmax_scale = softmax_scale = local_q.shape[-1] ** (-0.5)

        self_attn_out, self_attn_lse_hs = _flash_attn_varlen_forward_out_lse(
            q=local_q,
            k=local_k,
            v=local_v,
            cu_seqlens_q=self_attn_cu_seqlen,
            cu_seqlens_k=self_attn_cu_seqlen,
            max_seqlen_q=ctx.max_self_seqlen,
            max_seqlen_k=ctx.max_self_seqlen,
            softmax_scale=softmax_scale,
            causal=True,
            dropout_p=0.0,
        )

        fovis_attn_out, fovis_attn_lse_hs = _flash_attn_varlen_forward_out_lse(
            q=fovis_q,
            k=fovis_kv[:, 0],
            v=fovis_kv[:, 1],
            cu_seqlens_q=fovis_cu_seqlen_q,
            cu_seqlens_k=fovis_cu_seqlen_kv,
            max_seqlen_q=ctx.max_fovis_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
            dropout_p=0.0,
        )

        num_q_heads = local_q.shape[1]
        head_dim = local_q.shape[-1]
        self_attn_lse_local = self_attn_lse_hs.t().contiguous()
        fovis_attn_lse = fovis_attn_lse_hs.t().contiguous()

        output = torch.zeros(
            ctx.seqlen, num_q_heads, head_dim,
            dtype=torch.float32, device=local_q.device,
        )
        output_2d = output.view(-1, head_dim)

        self_lse_flat = torch.empty(
            ctx.seqlen * num_q_heads,
            dtype=self_attn_lse_local.dtype,
            device=local_q.device,
        )
        self_lse_flat.index_copy_(0, local_q_sh_indices, self_attn_lse_local.reshape(-1))
        self_attn_lse = self_lse_flat.view(ctx.seqlen, num_q_heads)

        max_lse_1d = self_lse_flat.clone()
        max_lse_1d = max_lse_1d.index_reduce(
            0, fovis_q_sh_indices, fovis_attn_lse.reshape(-1), "amax"
        )

        self_attn_lse = self_attn_lse - max_lse_1d.view_as(self_attn_lse)
        fovis_attn_lse = (
            fovis_attn_lse.reshape(-1)
            .sub(max_lse_1d.index_select(0, fovis_q_sh_indices))
            .reshape_as(fovis_attn_lse)
        )

        mixed_attn_se = self_attn_lse.exp()
        fovis_attn_se = fovis_attn_lse.exp()

        mixed_attn_se.view(-1).index_add_(
            0, fovis_q_sh_indices, fovis_attn_se.reshape(-1)
        )
        mixed_attn_lse = mixed_attn_se.log()

        self_factor_flat = (self_attn_lse - mixed_attn_lse).exp().view(-1)
        self_factor = self_factor_flat.index_select(0, local_q_sh_indices).view_as(
            self_attn_lse_local
        )
        self_attn_out = self_attn_out * self_factor.unsqueeze(-1)
        output_2d.index_add_(0, local_q_sh_indices, self_attn_out.reshape(-1, head_dim))

        mixed_lse_for_fovis = (
            mixed_attn_lse.view(-1)
            .index_select(0, fovis_q_sh_indices)
            .view_as(fovis_attn_lse)
        )
        factor = (fovis_attn_lse - mixed_lse_for_fovis).exp()
        fovis_attn_out = fovis_attn_out * factor.unsqueeze(-1)
        output_2d.index_add_(
            0,
            fovis_q_sh_indices,
            fovis_attn_out.reshape(-1, head_dim),
        )

        output = output.to(local_q.dtype)
        mixed_attn_lse = mixed_attn_lse + max_lse_1d.view_as(mixed_attn_se)

        ctx.save_for_backward(
            output,
            mixed_attn_lse,
            local_q,
            local_k,
            local_v,
            self_attn_cu_seqlen,
            fovis_q,
            fovis_kv,
            fovis_cu_seqlen_q,
            fovis_cu_seqlen_kv,
            fovis_q_sh_indices,
            local_q_sh_indices,
        )

        return output

    @staticmethod
    def backward(ctx, d_output):
        softmax_scale = ctx.softmax_scale

        (
            output,
            mixed_attn_vlse,
            local_q,
            local_k,
            local_v,
            self_attn_cu_seqlen,
            fovis_q,
            fovis_kv,
            fovis_cu_seqlen_q,
            fovis_cu_seqlen_kv,
            fovis_q_sh_indices,
            local_q_sh_indices,
        ) = ctx.saved_tensors

        d_output = d_output.contiguous()
        headdim = local_q.shape[-1]
        q_per_kv = fovis_q.shape[1]

        d_output_local = (
            d_output.view(-1, headdim)
            .index_select(0, local_q_sh_indices)
            .view_as(local_q)
        )
        output_local = (
            output.view(-1, headdim)
            .index_select(0, local_q_sh_indices)
            .view_as(local_q)
        )
        mixed_attn_vlse_local = (
            mixed_attn_vlse.view(-1)
            .index_select(0, local_q_sh_indices)
            .view(local_q.shape[0], local_q.shape[1])
            .t().contiguous()
        )

        dlocal_q, dlocal_k, dlocal_v, _ = _flash_attn_varlen_backward(
            dout=d_output_local,
            q=local_q,
            k=local_k,
            v=local_v,
            out=output_local,
            softmax_lse=mixed_attn_vlse_local,
            dq=None, dk=None, dv=None,
            cu_seqlens_q=self_attn_cu_seqlen,
            cu_seqlens_k=self_attn_cu_seqlen,
            max_seqlen_q=ctx.max_self_seqlen,
            max_seqlen_k=ctx.max_self_seqlen,
            softmax_scale=softmax_scale,
            causal=True,
            dropout_p=0.0,
            window_size=(-1, -1),
            softcap=0.0,
            alibi_slopes=None,
            deterministic=True,
        )

        d_fovis_output = (
            d_output.view(-1, headdim)
            .index_select(0, fovis_q_sh_indices)
            .view(-1, q_per_kv, headdim)
        )
        fovis_output = (
            output.view(-1, headdim)
            .index_select(0, fovis_q_sh_indices)
            .view(-1, q_per_kv, headdim)
        )
        mixed_attn_vlse_fovis = (
            mixed_attn_vlse.view(-1)
            .index_select(0, fovis_q_sh_indices)
            .view(-1, q_per_kv)
            .t().contiguous()
        )

        dmq, dmk, dmv, _ = _flash_attn_varlen_backward(
            dout=d_fovis_output,
            q=fovis_q,
            k=fovis_kv[:, 0],
            v=fovis_kv[:, 1],
            out=fovis_output,
            softmax_lse=mixed_attn_vlse_fovis,
            dq=None, dk=None, dv=None,
            cu_seqlens_q=fovis_cu_seqlen_q,
            cu_seqlens_k=fovis_cu_seqlen_kv,
            max_seqlen_q=ctx.max_fovis_seqlen_q,
            max_seqlen_k=ctx.max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
            dropout_p=0.0,
            window_size=(-1, -1),
            softcap=0.0,
            alibi_slopes=None,
            deterministic=True,
        )

        dmkv = torch.stack((dmk, dmv), dim=1)
        return (
            dlocal_q, dlocal_k, dlocal_v, None,
            dmq, dmkv, None, None, None, None, None, None, None, None,
        )




def _local_chunk_attn_only(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cr: ChunkResult,
    fovis_chunk_size: int,
) -> torch.Tensor:
    q = q.float().type_as(k)
    if cr.chunk_token_indices is not None:
        local_token_indices = cr.chunk_token_indices.to(torch.int64)
        local_q = q.index_select(0, local_token_indices)
        local_k = k.index_select(0, local_token_indices)
        local_v = v.index_select(0, local_token_indices)
    else:
        local_token_indices = None
        local_q, local_k, local_v = q, k, v

    max_self_seqlen = (
        int(cr.actual_sizes.max().item()) if cr.actual_sizes.numel() > 0 else fovis_chunk_size
    )
    local_out = flash_attn_varlen_func(
        local_q,
        local_k,
        local_v,
        cr.cu_chunk,
        cr.cu_chunk,
        max_self_seqlen,
        max_self_seqlen,
        causal=True,
    )
    if local_token_indices is None:
        return local_out

    out = torch.empty_like(q)
    out.index_copy_(0, local_token_indices, local_out)
    return out




def _compute_text_guided_chunk_importance(
    gate: torch.Tensor,
    visual_pos_mask_packed: torch.Tensor,
    gate_inf_mask: torch.Tensor,
) -> torch.Tensor:
    text_positions = ~visual_pos_mask_packed.bool()
    valid_text = ~gate_inf_mask[:, text_positions]
    text_affinity = gate[:, :, text_positions].masked_fill(
        ~valid_text[:, None, :], 0.0
    )
    counts = valid_text.sum(dim=-1).clamp_min(1).to(gate.dtype)
    return text_affinity.sum(dim=-1) / counts[:, None]


def _apply_intent_guidance(
    gate: torch.Tensor,
    visual_pos_mask_packed: torch.Tensor,
    gate_inf_mask: torch.Tensor,
    visual_chunk_mask: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    if alpha == 0.0:
        return gate
    prior = _compute_text_guided_chunk_importance(
        gate, visual_pos_mask_packed, gate_inf_mask
    )
    weight = visual_chunk_mask.to(gate.dtype) * alpha
    gate.mul_((1.0 - weight)[:, None, None])
    gate.add_((prior * weight[:, None])[:, :, None])
    
    gate.masked_fill_(gate_inf_mask[:, None, :], -float("inf"))
    return gate


def _select_remote_chunks(gate: torch.Tensor, k: int):
    if k == 2:
        first_values, first_indices = gate.max(dim=0)
        remaining = gate.clone()
        remaining.scatter_(0, first_indices.unsqueeze(0), -float("inf"))
        second_values, second_indices = remaining.max(dim=0)
        return (torch.stack((first_values, second_values)),
                torch.stack((first_indices, second_indices)))
    if k == 1:
        values, indices = gate.max(dim=0)
        return values.unsqueeze(0), indices.unsqueeze(0)
    return torch.topk(gate, k=k, dim=0, largest=True, sorted=False)


def fovis_attn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    fovis_chunk_size: int,
    fovis_topk: int,
    visual_pos_mask_packed: torch.Tensor = None,
    q_gate: torch.Tensor = None,
    k_gate: torch.Tensor = None,
    visual_grid_sizes: Optional[List[Tuple[int, ...]]] = None,
    text_guide_alpha: float = 0.3,
) -> torch.Tensor:
    if not 0.0 <= text_guide_alpha <= 1.0:
        raise ValueError("text_guide_alpha must lie in [0, 1]")
    seqlen, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]

    assert num_q_heads % num_kv_heads == 0, (
        f"num_q_heads={num_q_heads} must be divisible by num_kv_heads={num_kv_heads}"
    )
    q_per_kv = num_q_heads // num_kv_heads
    configured_topk = int(fovis_topk)

    kv = torch.stack((k, v), dim=1)

    cr = calc_chunks_visual_aware(
        cu_seqlens,
        fovis_chunk_size,
        visual_pos_mask_packed,
        visual_grid_sizes,
    )

    fovis_topk = min(fovis_topk - 1, cr.num_filtered_chunk)
    if fovis_topk <= 0:
        if _efficiency_stats_enabled:
            local_pairs = int(
                (cr.actual_sizes.long() * (cr.actual_sizes.long() + 1) // 2).sum().item()
            ) * num_q_heads
            batch_sizes = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
            dense_pairs = int((batch_sizes * (batch_sizes + 1) // 2).sum().item()) * num_q_heads
            local_flops = 4 * head_dim * local_pairs
            dense_flops = 4 * head_dim * dense_pairs
            _record_efficiency_stats(
                seqlen=seqlen,
                num_chunks=int(cr.actual_sizes.numel()),
                configured_topk=configured_topk,
                effective_remote_topk=0,
                local_pairs=local_pairs,
                routed_pairs=0,
                dense_pairs=dense_pairs,
                local_flops=local_flops,
                routed_flops=0,
                router_flops=0,
                dense_flops=dense_flops,
            )
        return _local_chunk_attn_only(q, k, v, cr, fovis_chunk_size)

    filtered_sizes = cr.actual_sizes[cr.filtered_chunk_indices]

    flat_filtered_indices, chunk_idx_per_tok, cu_filtered = _build_filtered_kv_indices_varlen(
        cr.cu_chunk,
        cr.filtered_chunk_indices,
        filtered_sizes,
        q.device,
        chunk_token_indices=cr.chunk_token_indices,
    )

    filtered_kv = kv.index_select(0, flat_filtered_indices)
    total_filtered_tokens = int(filtered_sizes.sum().item())

    k_for_gate = (k_gate if k_gate is not None else k).float()
    q_for_gate = (q_gate if q_gate is not None else q).float()

    filtered_k_gate = k_for_gate.index_select(0, flat_filtered_indices)

    key_gate_weight = torch.zeros(
        cr.num_filtered_chunk, num_kv_heads, head_dim,
        dtype=torch.float32, device=q.device,
    )
    key_gate_weight.view(cr.num_filtered_chunk, -1).index_add_(
        0,
        chunk_idx_per_tok.long(),
        filtered_k_gate.view(total_filtered_tokens, -1),
    )
    key_gate_weight = key_gate_weight / filtered_sizes.view(-1, 1, 1).float()

    key_gate_normed = F.normalize(key_gate_weight, dim=-1)
    key_gate_expanded = key_gate_normed.repeat_interleave(q_per_kv, dim=1)
    q_gate_normed = F.normalize(q_for_gate, dim=-1)

    gate = torch.einsum("nhd,shd->nhs", key_gate_expanded, q_gate_normed)

    q = q.float().type_as(k)

    if cr.chunk_token_indices is not None:
        local_token_indices = cr.chunk_token_indices.to(torch.int64)
        local_q = q.index_select(0, local_token_indices)
        local_k = k.index_select(0, local_token_indices)
        local_v = v.index_select(0, local_token_indices)
    else:
        local_token_indices = torch.arange(seqlen, device=q.device, dtype=torch.int64)
        local_q, local_k, local_v = q, k, v

    local_q_sh_indices = (
        local_token_indices[:, None] * num_q_heads
        + torch.arange(num_q_heads, device=q.device, dtype=torch.int64)[None, :]
    ).reshape(-1)
    self_attn_cu_seqlen = cr.cu_chunk
    max_self_seqlen = (
        int(cr.actual_sizes.max().item()) if cr.actual_sizes.numel() > 0 else fovis_chunk_size
    )

    gate_seq_idx = torch.arange(0, seqlen, device=q.device, dtype=torch.int32)[
        None, :
    ].expand(cr.num_filtered_chunk, -1)

    if cr.chunk_max_global_pos is not None:
        chunk_max_pos = cr.chunk_max_global_pos[cr.filtered_chunk_indices] + 1
    elif cr.chunk_token_indices is not None:
        chunk_ends = cr.cu_chunk[cr.filtered_chunk_indices + 1].long()
        chunk_max_pos = cr.chunk_token_indices[chunk_ends - 1].to(torch.int32) + 1
    else:
        chunk_max_pos = cr.cu_chunk[cr.filtered_chunk_indices + 1]

    batch_end = cu_seqlens[cr.chunk_to_batch[cr.filtered_chunk_indices] + 1]
    gate_inf_mask = (
        (gate_seq_idx < chunk_max_pos[:, None]) | (gate_seq_idx >= batch_end[:, None])
    )
    gate.masked_fill_(gate_inf_mask.unsqueeze(1), -float("inf"))

    if visual_pos_mask_packed is not None and text_guide_alpha > 0.0:
        
        
        candidate_starts = cr.cu_chunk[cr.filtered_chunk_indices].long()
        if cr.chunk_token_indices is not None:
            candidate_starts = cr.chunk_token_indices[candidate_starts].long()
        visual_chunk_mask = visual_pos_mask_packed[candidate_starts].bool()
        gate = _apply_intent_guidance(
            gate, visual_pos_mask_packed, gate_inf_mask,
            visual_chunk_mask, text_guide_alpha,
        )

    _, gate_top_k_idx = _select_remote_chunks(gate, fovis_topk)
    gate_mask = torch.logical_not(gate.isinf())
    gate_idx_mask = torch.zeros_like(gate_mask)
    gate_idx_mask.scatter_(0, gate_top_k_idx, True)
    gate_mask = gate_mask & gate_idx_mask

    gate_mask_kv = gate_mask.view(cr.num_filtered_chunk, num_kv_heads, q_per_kv, seqlen)
    expert_active = gate_mask_kv.any(dim=2)

    expert_active_flat = expert_active.reshape(cr.num_filtered_chunk * num_kv_heads, seqlen)
    act_expert_idx, act_seq_idx = expert_active_flat.nonzero(as_tuple=True)

    kv_head_of_sel = act_expert_idx % num_kv_heads
    q_head_start = kv_head_of_sel * q_per_kv
    q_head_offsets = torch.arange(q_per_kv, device=q.device)
    q_head_indices = q_head_start[:, None] + q_head_offsets[None, :]

    fovis_q = q[act_seq_idx[:, None], q_head_indices, :]
    fovis_seqlen_q = expert_active_flat.sum(dim=-1)

    if _efficiency_stats_enabled:
        local_pairs = int(
            (cr.actual_sizes.long() * (cr.actual_sizes.long() + 1) // 2).sum().item()
        ) * num_q_heads
        expert_sizes_for_stats = filtered_sizes.repeat_interleave(num_kv_heads).long()
        routed_pairs = int(
            (fovis_seqlen_q.long() * expert_sizes_for_stats).sum().item()
        ) * q_per_kv
        batch_sizes = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        dense_pairs = int((batch_sizes * (batch_sizes + 1) // 2).sum().item()) * num_q_heads

        local_flops = 4 * head_dim * local_pairs
        routed_flops = 4 * head_dim * routed_pairs
        dense_flops = 4 * head_dim * dense_pairs
        
        
        
        router_flops = (
            2 * cr.num_filtered_chunk * seqlen * num_q_heads * head_dim
        )
        _record_efficiency_stats(
            seqlen=seqlen,
            num_chunks=int(cr.actual_sizes.numel()),
            configured_topk=configured_topk,
            effective_remote_topk=int(fovis_topk),
            local_pairs=local_pairs,
            routed_pairs=routed_pairs,
            dense_pairs=dense_pairs,
            local_flops=local_flops,
            routed_flops=routed_flops,
            router_flops=router_flops,
            dense_flops=dense_flops,
        )

    fovis_q_sh_indices = (
        act_seq_idx[:, None] * num_q_heads + q_head_indices
    ).reshape(-1)

    q_zero_mask = fovis_seqlen_q == 0
    valid_expert_mask = ~q_zero_mask
    zero_expert_count = int(q_zero_mask.sum().item())

    valid_fovis_seqlen_q = fovis_seqlen_q[valid_expert_mask]
    max_fovis_seqlen_q = (
        int(valid_fovis_seqlen_q.max().item()) if valid_fovis_seqlen_q.numel() > 0 else 0
    )
    if max_fovis_seqlen_q <= 0:
        return _local_chunk_attn_only(q, k, v, cr, fovis_chunk_size)

    fovis_cu_seqlen_q = torch.cat([
        torch.tensor([0], device=q.device, dtype=fovis_seqlen_q.dtype),
        valid_fovis_seqlen_q.cumsum(0),
    ]).to(torch.int32)

    fovis_kv_full, expert_sizes = _build_fovis_kv_varlen(
        filtered_kv, filtered_sizes, cu_filtered, num_kv_heads, head_dim, q.device
    )

    if zero_expert_count > 0:
        expert_idx_all = torch.repeat_interleave(
            torch.arange(expert_sizes.shape[0], device=q.device, dtype=torch.int64),
            expert_sizes.long(),
        )
        keep_tok = valid_expert_mask[expert_idx_all]
        fovis_kv_full = fovis_kv_full[keep_tok]
        valid_expert_sizes = expert_sizes[valid_expert_mask]
    else:
        valid_expert_sizes = expert_sizes

    fovis_cu_seqlen_kv = torch.zeros(
        valid_expert_sizes.shape[0] + 1, dtype=torch.int32, device=q.device
    )
    fovis_cu_seqlen_kv[1:] = valid_expert_sizes.to(torch.int32).cumsum(0)

    max_seqlen_k = (
        int(filtered_sizes.max().item()) if cr.num_filtered_chunk > 0 else fovis_chunk_size
    )

    assert fovis_cu_seqlen_kv.shape == fovis_cu_seqlen_q.shape, (
        f"shape mismatch: fovis_cu_seqlen_kv {fovis_cu_seqlen_kv.shape} "
        f"!= fovis_cu_seqlen_q {fovis_cu_seqlen_q.shape}"
    )

    return MixedAttention.apply(
        local_q,
        local_k,
        local_v,
        self_attn_cu_seqlen,
        fovis_q,
        fovis_kv_full,
        fovis_cu_seqlen_q,
        fovis_cu_seqlen_kv,
        max_self_seqlen,
        max_fovis_seqlen_q,
        max_seqlen_k,
        fovis_q_sh_indices,
        local_q_sh_indices,
        seqlen,
    )
