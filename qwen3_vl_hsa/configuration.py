"""
Configuration classes for Qwen3-VL-HSA.
"""

from transformers import PretrainedConfig
from typing import Optional, List


class Qwen3VLHSAVisionConfig(PretrainedConfig):
    """Vision configuration for HSA-enhanced Qwen3-VL."""

    model_type = "qwen3_vl_hsa_vision"

    def __init__(
        self,
        # Original Qwen3-VL vision config
        depth: int = 27,
        hidden_size: int = 1152,
        hidden_act: str = "gelu_pytorch_tanh",
        intermediate_size: int = 4304,
        num_heads: int = 16,
        in_channels: int = 3,
        patch_size: int = 16,
        spatial_merge_size: int = 2,
        temporal_patch_size: int = 2,
        out_hidden_size: int = 3584,
        num_position_embeddings: int = 2304,
        deepstack_visual_indexes: Optional[List[int]] = None,
        initializer_range: float = 0.02,

        # HSA-specific config
        enable_hsa: bool = True,
        chunk_spatial_size: int = 8,
        chunk_size: int = 64,
        retrieval_dim: int = 512,
        num_retrieval_heads: int = 1,
        num_kv_heads: int = 28,
        num_attention_heads: int = 28,
        head_dim: int = 128,
        enable_qk_norm: bool = True,
        enable_lmk_norm: bool = True,
        enable_gumbel_noise: bool = True,
        enable_softmax: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Original config
        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.out_hidden_size = out_hidden_size
        self.num_position_embeddings = num_position_embeddings
        self.deepstack_visual_indexes = deepstack_visual_indexes or [8, 16, 24]
        self.initializer_range = initializer_range

        # HSA config
        self.enable_hsa = enable_hsa
        self.chunk_spatial_size = chunk_spatial_size
        self.chunk_size = chunk_size
        self.retrieval_dim = retrieval_dim
        self.num_retrieval_heads = num_retrieval_heads
        self.num_kv_heads = num_kv_heads
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.enable_qk_norm = enable_qk_norm
        self.enable_lmk_norm = enable_lmk_norm
        self.enable_gumbel_noise = enable_gumbel_noise
        self.enable_softmax = enable_softmax


class Qwen3VLHSATextConfig(PretrainedConfig):
    """Text configuration for HSA-enhanced Qwen3-VL."""

    model_type = "qwen3_vl_hsa_text"

    def __init__(
        self,
        # Original Qwen3-VL text config
        vocab_size: int = 151936,
        hidden_size: int = 4096,
        intermediate_size: int = 22016,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 32,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 128000,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        rope_parameters: Optional[dict] = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        pad_token_id: Optional[int] = None,

        # HSA-specific config
        chunk_topk: int = 8,
        chunk_size: int = 64,
        retrieval_dim: int = 512,
        num_retrieval_heads: int = 1,
        enable_qk_norm: bool = True,
        enable_lmk_norm: bool = True,
        enable_softmax1: bool = False,
        prefer_triton: bool = False,
        use_gradient_checkpointing: bool = False,
        enable_gumbel_noise: bool = True,
        enable_softmax: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Original config
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.rope_parameters = rope_parameters or {}
        self.pad_token_id = pad_token_id

        # HSA config
        self.chunk_topk = chunk_topk
        self.chunk_size = chunk_size
        self.retrieval_dim = retrieval_dim
        self.num_retrieval_heads = num_retrieval_heads
        self.enable_qk_norm = enable_qk_norm
        self.enable_lmk_norm = enable_lmk_norm
        self.enable_softmax1 = enable_softmax1
        self.prefer_triton = prefer_triton
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.enable_gumbel_noise = enable_gumbel_noise
        self.enable_softmax = enable_softmax


class Qwen3VLHSAConfig(PretrainedConfig):
    """
    Main configuration class for Qwen3-VL-HSA.

    This configuration manages both vision and text model configs,
    and ensures HSA-specific parameters are properly propagated.

    Example:
        >>> from configuration import Qwen3VLHSAConfig
        >>> config = Qwen3VLHSAConfig(
        ...     enable_hsa=True,
        ...     chunk_spatial_size=8,
        ...     chunk_topk=8,
        ...     hsa_layer_indices=[8, 16, 24],
        ...     enable_gumbel_noise=True,  # Enable learnable top-k
        ... )
    """

    model_type = "qwen3_vl_hsa"
    sub_configs = {
        "vision_config": Qwen3VLHSAVisionConfig,
        "text_config": Qwen3VLHSATextConfig,
    }

    def __init__(
        self,
        vision_config: Optional[dict] = None,
        text_config: Optional[dict] = None,

        # HSA global config
        enable_hsa: bool = True,
        chunk_spatial_size: int = 8,
        chunk_topk: int = 8,
        hsa_layer_indices: Optional[List[int]] = None,
        retrieval_dim: int = 512,
        num_retrieval_heads: int = 1,
        enable_qk_norm: bool = True,
        enable_lmk_norm: bool = True,
        enable_softmax1: bool = False,
        prefer_triton: bool = False,
        enable_gumbel_noise: bool = True,
        enable_softmax: bool = False,

        # Token IDs (from base Qwen3-VL)
        image_token_id: int = 151655,
        video_token_id: int = 151656,
        vision_start_token_id: int = 151652,
        vision_end_token_id: int = 151653,
        tie_word_embeddings: bool = False,

        **kwargs,
    ):
        super().__init__(**kwargs)

        # Calculate chunk_size from spatial size
        chunk_size = chunk_spatial_size ** 2

        # Create text config first (to get head parameters)
        if isinstance(text_config, dict):
            text_config['chunk_topk'] = chunk_topk
            text_config['chunk_size'] = chunk_size
            text_config['retrieval_dim'] = retrieval_dim
            text_config['num_retrieval_heads'] = num_retrieval_heads
            text_config['enable_qk_norm'] = enable_qk_norm
            text_config['enable_lmk_norm'] = enable_lmk_norm
            text_config['enable_softmax1'] = enable_softmax1
            text_config['prefer_triton'] = prefer_triton
            text_config['enable_gumbel_noise'] = enable_gumbel_noise
            text_config['enable_softmax'] = enable_softmax
            self.text_config = Qwen3VLHSATextConfig(**text_config)
        elif text_config is None:
            self.text_config = Qwen3VLHSATextConfig(
                chunk_topk=chunk_topk,
                chunk_size=chunk_size,
                retrieval_dim=retrieval_dim,
                num_retrieval_heads=num_retrieval_heads,
                enable_qk_norm=enable_qk_norm,
                enable_lmk_norm=enable_lmk_norm,
                enable_softmax1=enable_softmax1,
                prefer_triton=prefer_triton,
                enable_gumbel_noise=enable_gumbel_noise,
                enable_softmax=enable_softmax,
            )
        else:
            self.text_config = text_config

        if isinstance(vision_config, dict):
            vision_config['enable_hsa'] = enable_hsa
            vision_config['chunk_spatial_size'] = chunk_spatial_size
            vision_config['chunk_size'] = chunk_size
            vision_config['retrieval_dim'] = retrieval_dim
            vision_config['num_retrieval_heads'] = num_retrieval_heads
            vision_config['enable_qk_norm'] = enable_qk_norm
            vision_config['enable_lmk_norm'] = enable_lmk_norm
            vision_config['enable_gumbel_noise'] = enable_gumbel_noise
            vision_config['enable_softmax'] = enable_softmax
            vision_config['num_kv_heads'] = self.text_config.num_key_value_heads
            vision_config['num_attention_heads'] = self.text_config.num_attention_heads
            vision_config['head_dim'] = self.text_config.head_dim
            self.vision_config = Qwen3VLHSAVisionConfig(**vision_config)

        elif vision_config is None:
            self.vision_config = Qwen3VLHSAVisionConfig(
                enable_hsa=enable_hsa,
                chunk_spatial_size=chunk_spatial_size,
                chunk_size=chunk_size,
                retrieval_dim=retrieval_dim,
                num_retrieval_heads=num_retrieval_heads,
                enable_qk_norm=enable_qk_norm,
                enable_lmk_norm=enable_lmk_norm,
                enable_gumbel_noise=enable_gumbel_noise,
                enable_softmax=enable_softmax,
                num_kv_heads=self.text_config.num_key_value_heads,
                num_attention_heads=self.text_config.num_attention_heads,
                head_dim=self.text_config.head_dim,
            )
        else:
            self.vision_config = vision_config

        # Global HSA config
        self.enable_hsa = enable_hsa
        self.chunk_spatial_size = chunk_spatial_size
        self.chunk_size = chunk_size
        self.chunk_topk = chunk_topk
        self.retrieval_dim = retrieval_dim
        self.num_retrieval_heads = num_retrieval_heads


        if hsa_layer_indices is None:
            hsa_layer_indices = [8, 16, 24]

        self.hsa_layer_indices = hsa_layer_indices
        self.enable_qk_norm = enable_qk_norm
        self.enable_lmk_norm = enable_lmk_norm
        self.enable_softmax1 = enable_softmax1
        self.prefer_triton = prefer_triton
        self.enable_gumbel_noise = enable_gumbel_noise
        self.enable_softmax = enable_softmax

        # Token IDs
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        self.tie_word_embeddings = tie_word_embeddings

    def to_dict(self):
        """Convert config to dictionary."""
        output = super().to_dict()

        if hasattr(self.vision_config, 'to_dict'):
            output['vision_config'] = self.vision_config.to_dict()
        else:
            output['vision_config'] = vars(self.vision_config)

        if hasattr(self.text_config, 'to_dict'):
            output['text_config'] = self.text_config.to_dict()
        else:
            output['text_config'] = vars(self.text_config)

        return output



try:
    Qwen3VLHSAVisionConfig.register_for_auto_class()
    Qwen3VLHSATextConfig.register_for_auto_class()
    Qwen3VLHSAConfig.register_for_auto_class()
except AttributeError:
    pass


__all__ = [
    'Qwen3VLHSAVisionConfig',
    'Qwen3VLHSATextConfig',
    'Qwen3VLHSAConfig',
]