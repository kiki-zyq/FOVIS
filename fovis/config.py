from dataclasses import dataclass
import math


@dataclass(frozen=True)
class FOVISConfig:
    fovis_chunk_size: int = 256
    fovis_topk: int = 3
    intent_alpha: float = 0.3

    def __post_init__(self):
        for name in ("fovis_chunk_size", "fovis_topk"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.intent_alpha) or not 0 <= self.intent_alpha <= 1:
            raise ValueError("intent_alpha must be finite and in [0, 1]")
