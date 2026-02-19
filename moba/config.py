"""MoBA Configuration"""
from dataclasses import dataclass


@dataclass
class MoBAConfig:
    """MoBA attention configuration"""
    moba_chunk_size: int = 256
    moba_topk: int = 8

    def __post_init__(self):
        assert self.moba_chunk_size > 0, "chunk_size must be positive"
        assert self.moba_topk > 0, "topk must be positive"
