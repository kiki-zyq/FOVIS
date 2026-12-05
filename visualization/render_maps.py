"""Render one mean attention overlay per selected decoder layer."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from matplotlib import colormaps


def prepare(raw, sigma, percentile):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Attention must be a finite nonnegative 2D array")
    total = float(raw.sum())
    weights = raw / total if total else np.zeros_like(raw)
    smooth = gaussian_filter(weights, sigma, mode="nearest")
    if smooth.sum():
        smooth /= smooth.sum()
    vmax = max(float(np.percentile(smooth, percentile)), 1e-30)
    return weights, smooth, vmax, total


def overlay(image, field, cmap, alpha):
    scalar = np.asarray(Image.fromarray(field.astype(np.float32)).resize(image.size, Image.Resampling.BILINEAR))
    heat = Image.fromarray((colormaps[cmap](scalar)[..., :3] * 255).round().astype(np.uint8))
    return Image.blend(image, heat, alpha)


def render_mean(image_path, output, captured, cfg):
    if not 0 <= cfg["alpha"] <= 1 or cfg["sigma"] < 0 or not 0 < cfg["upper_percentile"] <= 100 or cfg["preview_max_edge"] < 1:
        raise ValueError("Invalid rendering settings")
    layers = captured["layer_indices"]
    positions = sorted(set(captured["positions"]))
    if not layers or len(set(layers)) != len(layers) or any(type(layer) is not int or layer < 0 for layer in layers):
        raise ValueError("Layer indices must be unique nonnegative integers")
    if not positions:
        raise ValueError("Select at least one query token")
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((cfg["preview_max_edge"], cfg["preview_max_edge"]), Image.Resampling.LANCZOS)
    paths = []
    for layer in layers:
        rows = {p: np.asarray(captured["maps"][f"L{layer}_p{p}_mean"], dtype=np.float64) for p in positions}
        mean = np.mean(list(rows.values()), axis=0)
        query_maps = [np.mean([rows[p] for p in group["positions"]], axis=0) for group in captured["query_groups"]]
        prepared = [prepare(raw, cfg["sigma"], cfg["upper_percentile"]) for raw in [*query_maps, mean]]
        common_vmax = max(item[2] for item in prepared)
        field = np.clip(prepared[-1][1] / common_vmax, 0, 1)
        result = overlay(image, field, cfg["colormap"], cfg["alpha"])
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"L{layer}_phrase_mean.png"
        result.save(path, optimize=True)
        paths.append(path)
    return paths
