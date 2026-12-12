"""Spatial geometry for H3 CineScale refinement.

The H3 temporal axis is deliberately never interpolated or warped.
"""

import math


def validate_canvas(width, height):
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("H3 canvas dimensions must be positive multiples of 32")
    return width, height


def padded_canvas(width, height):
    """Return the smallest H3 canvas that contains the requested output."""
    if width <= 0 or height <= 0:
        raise ValueError("Output dimensions must be positive")
    return math.ceil(width / 32) * 32, math.ceil(height / 32) * 32


def resize_video_latent_spatial(latent, width, height):
    """Resize (B,C,T,H,W) video latents without interpolating time."""
    import torch.nn.functional as F

    validate_canvas(width, height)
    if latent.ndim != 5:
        raise ValueError("Expected video latent shape (B,C,T,H,W)")
    target_h, target_w = height // 16, width // 16
    batch, channels, frames, source_h, source_w = latent.shape
    if (source_h, source_w) == (target_h, target_w):
        return latent
    spatial = latent.permute(0, 2, 1, 3, 4).reshape(
        batch * frames, channels, source_h, source_w)
    spatial = F.interpolate(spatial.float(), size=(target_h, target_w),
                            mode="bilinear", align_corners=False)
    return spatial.reshape(batch, frames, channels, target_h, target_w).permute(
        0, 2, 1, 3, 4).to(latent.dtype)


def training_rope_spans(width=1344, height=768):
    """Return native H3 height/width RoPE spans in coordinate units.

    H3 normalizes spatial positions by the square root of latent area, so
    high-resolution token spacing is smaller than native token spacing.
    """
    validate_canvas(width, height)
    latent_h, latent_w = height // 16, width // 16
    token_h, token_w = height // 32, width // 32
    sqrt_area = math.sqrt(latent_h * latent_w)
    step_h = 32 * (latent_h / sqrt_area) / token_h
    step_w = 32 * (latent_w / sqrt_area) / token_w
    return (token_h - 1) * step_h, (token_w - 1) * step_w


def training_rope_steps(width=1344, height=768):
    """Return native H3 spatial RoPE steps for height and width."""
    validate_canvas(width, height)
    latent_h, latent_w = height // 16, width // 16
    token_h, token_w = height // 32, width // 32
    sqrt_area = math.sqrt(latent_h * latent_w)
    ratio_h = latent_h / sqrt_area
    ratio_w = latent_w / sqrt_area
    step_h = 32.0 * ratio_h / token_h
    step_w = 32.0 * ratio_w / token_w
    return step_h, step_w


def training_rope_bounds(width=1344, height=768):
    """Return inclusive native H3 spatial RoPE coordinate bounds."""
    validate_canvas(width, height)
    latent_h, latent_w = height // 16, width // 16
    token_h, token_w = height // 32, width // 32
    sqrt_area = math.sqrt(latent_h * latent_w)
    ratio_h, ratio_w = latent_h / sqrt_area, latent_w / sqrt_area
    low_h, low_w = (1.0 - ratio_h) * 16.0, (1.0 - ratio_w) * 16.0
    step_h = 32.0 * ratio_h / token_h
    step_w = 32.0 * ratio_w / token_w
    high_h = low_h + (token_h - 1) * step_h
    high_w = low_w + (token_w - 1) * step_w
    return (low_h, high_h), (low_w, high_w)


def training_tile_geometry(width=1344, height=768, fraction=0.2):
    """Return H3's trained query and halo sizes in token counts."""
    validate_canvas(width, height)
    token_h, token_w = height // 32, width // 32
    tile_h = max(1, math.floor(token_h * fraction + 0.5))
    tile_w = max(1, math.floor(token_w * fraction + 0.5))
    return tile_h, tile_w, tile_h, tile_w


