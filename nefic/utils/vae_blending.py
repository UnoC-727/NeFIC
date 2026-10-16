from functools import lru_cache

import torch
from diffusers import AutoencoderKLCogVideoX


@lru_cache(maxsize=32)
def _blend_weights(extent, dimension, device, dtype):
    shape = [1] * 5
    shape[dimension] = extent
    ratios = [position / extent for position in range(extent)]
    with torch.inference_mode(False):
        left = torch.tensor([1 - ratio for ratio in ratios], device=device, dtype=dtype)
        right = torch.tensor(ratios, device=device, dtype=dtype)
    return left.reshape(shape), right.reshape(shape)


def _blend(a, b, extent, dimension):
    extent = min(a.shape[dimension], b.shape[dimension], extent)
    if extent <= 0:
        return b
    previous = a.narrow(dimension, a.shape[dimension] - extent, extent)
    current = b.narrow(dimension, 0, extent)
    math_dtype = torch.float32 if b.dtype in (torch.float16, torch.bfloat16) else b.dtype
    left, right = _blend_weights(extent, dimension, b.device, math_dtype)
    previous_product = (previous.to(math_dtype) * left).to(b.dtype)
    current_product = (current.to(math_dtype) * right).to(b.dtype)
    current.copy_(previous_product + current_product)
    return b


class NeFICVideoAutoencoder(AutoencoderKLCogVideoX):
    def blend_v(self, a, b, blend_extent):
        return _blend(a, b, blend_extent, dimension=3)

    def blend_h(self, a, b, blend_extent):
        return _blend(a, b, blend_extent, dimension=4)
