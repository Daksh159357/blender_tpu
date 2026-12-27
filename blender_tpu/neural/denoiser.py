"""v0.2 interface only. Do not enable until unbiased convergence is verified against a reference."""
import dataclasses
from typing import Protocol
import numpy as np


@dataclasses.dataclass
class GBuffer:
    rgb: np.ndarray        # linear FP32 [H,W,3]
    albedo: np.ndarray     # [H,W,3]
    normal: np.ndarray     # [H,W,3] world space
    depth: np.ndarray      # [H,W] ray distance, 0 = miss
    roughness: np.ndarray  # [H,W]
    motion: np.ndarray     # [H,W,2] pixels; not produced by v0.1


class Denoiser(Protocol):
    def __call__(self, g: GBuffer) -> np.ndarray: ...   # BF16/FP16 allowed inside


class Identity:
    def __call__(self, g):
        return g.rgb
