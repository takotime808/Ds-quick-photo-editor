# Copyright (c) 2025 takotime808
"""Mock tools inspired by Skylum Luminar NEO to enhance beach engagement photos.

These functions roughly imitate automated adjustments that might be
applied to images taken around sunset.  They use the Pillow and numpy
packages for basic image processing and are meant for demonstration
purposes only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path
from glob import glob
from tqdm import tqdm

@dataclass
class EnhancementConfig:
    """Configuration parameters for the enhancement pipeline."""

    warmth: float = 1.15
    sky_boost: float = 1.5
    skin_smooth_radius: float = 1.0
    vignette_strength: float = 0.3
    exposure_compensation: float = 0.9
    hdr_strength: float = 0.5


def compensate_exposure(image: Image.Image, factor: float = 0.9) -> Image.Image:
    """Reduce overall brightness to recover highlights."""
    arr = np.array(image).astype(float)
    arr *= factor
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def enhance_warmth(image: Image.Image, factor: float = 1.15) -> Image.Image:
    """Increase red channel and decrease blue to simulate golden hour."""
    r, g, b = image.split()
    r = r.point(lambda i: min(int(i * factor), 255))
    b = b.point(lambda i: int(i * (2 - factor)))
    return Image.merge("RGB", (r, g, b))


def enhance_sky(image: Image.Image, boost: float = 1.5) -> Image.Image:
    """Apply a vertical gradient to increase sky brightness and saturation."""
    arr = np.array(image).astype(float)
    h, w, _ = arr.shape
    gradient = np.linspace(boost, 1.0, h).reshape(h, 1, 1)
    arr *= gradient
    arr = np.clip(arr, 0, 255).astype("uint8")
    return Image.fromarray(arr)


def apply_hdr(image: Image.Image, strength: float = 0.5) -> Image.Image:
    """Boost local contrast for a subtle HDR effect."""
    percent = int(200 * strength)
    return image.filter(ImageFilter.UnsharpMask(radius=2, percent=percent, threshold=3))


def smooth_skin(image: Image.Image, radius: float = 1.0) -> Image.Image:
    """Light Gaussian blur to soften skin tones."""
    return image.filter(ImageFilter.GaussianBlur(radius))


def apply_vignette(image: Image.Image, strength: float = 0.3) -> Image.Image:
    """Darken edges to draw focus toward the couple."""
    w, h = image.size
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xv, yv = np.meshgrid(x, y)
    mask = 1 - strength * np.sqrt(xv ** 2 + yv ** 2)
    mask = np.clip(mask, 0, 1)
    arr = np.array(image).astype(float)
    arr *= mask[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def auto_enhance(image: Image.Image, config: EnhancementConfig | None = None) -> Image.Image:
    """Run a sequence of enhancements mimicking a Luminar preset."""
    cfg = config or EnhancementConfig()
    img = compensate_exposure(image, cfg.exposure_compensation)
    img = enhance_warmth(img, cfg.warmth)
    img = enhance_sky(img, cfg.sky_boost)
    img = apply_hdr(img, cfg.hdr_strength)
    img = smooth_skin(img, cfg.skin_smooth_radius)
    img = apply_vignette(img, cfg.vignette_strength)
    return img


if __name__ == "__main__":

    img_extension = "JPG"
    suffix = "_enhanced" # ""

    here = Path(__file__).resolve().parent
    img_dir_path = here / "images"

    img_list = glob(f"{str(img_dir_path)}/*.{img_extension}")
    img_list.sort()
    for img_path in tqdm(img_list):
        img_path = Path(img_path)
        if img_path.exists():
            original = Image.open(img_path)
            enhanced = auto_enhance(original)
            stem_name = img_path.stem
            out_path = here / "images" / "_out" / f"{stem_name}{suffix}.{img_extension}"
            # print(out_path)
            # out_path = here / "images" / "_out" / "enhanced_sample.jpg"
            enhanced.save(out_path)
            # print(f"Enhanced image saved to {out_path}")
        else:
            print(f"Sample image not found at: {img_path}")
