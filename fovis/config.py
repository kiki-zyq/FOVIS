"""FOVIS Configuration"""
from dataclasses import dataclass


@dataclass
class FOVISConfig:
    """FOVIS attention configuration"""
    fovis_chunk_size: int = 256
    fovis_topk: int = 8

    def __post_init__(self):
        assert self.fovis_chunk_size > 0, "chunk_size must be positive"
        assert self.fovis_topk > 0, "topk must be positive"
