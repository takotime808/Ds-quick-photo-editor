# Copyright (c) 2025 takotime808
"""Utilities for enhancing beach engagement photos taken near sunset."""

from PIL import Image, ImageEnhance


def enhance_sunset(image: Image.Image) -> Image.Image:
    """Warm up and boost contrast for sunset beach photos.

    Parameters
    ----------
    image: PIL.Image.Image
        The input photograph.

    Returns
    -------
    PIL.Image.Image
        The edited photograph with warmer tones and extra pop.
    """

    if image.mode != "RGB":
        image = image.convert("RGB")

    r, g, b = image.split()
    r = r.point(lambda i: min(255, int(i * 1.1)))
    b = b.point(lambda i: int(i * 0.9))
    image = Image.merge("RGB", (r, g, b))

    image = ImageEnhance.Color(image).enhance(1.3)
    image = ImageEnhance.Contrast(image).enhance(1.2)

    return image