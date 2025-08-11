"""
beach_engagement_edit.py

Load Canon CR3 or JPG and apply a beach-portrait lighting preset that:
- compresses highlights (protect whites)
- lifts shadows
- adds gentle warmth
- reduces cyan/blue saturation (avoid sea/sky cast on skin)
- mild clarity (local contrast)
- subtle vignette

Usage:
    python beach_engagement_edit.py input.CR3
    python beach_engagement_edit.py input.jpg -o output.jpg
    # Programmatic:
    from beach_engagement_edit import process_file
    process_file("in.jpg", "out.jpg", auto=True)
"""

import os
import argparse
from typing import Optional
import numpy as np
import cv2

# rawpy is optional so JPG still works even if it's not installed.
try:
    import rawpy  # type: ignore
    HAS_RAWPY = True
except Exception:
    HAS_RAWPY = False


def _read_image_any(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".cr3":
        if not HAS_RAWPY:
            raise RuntimeError("Reading CR3 requires rawpy. Install with: pip install rawpy")
        with rawpy.imread(path) as raw:
            rgb16 = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=True,
                output_bps=16,
                gamma=(1, 1),
                user_sat=raw.saturation_level,
                bright=1.0,
                demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
                highlight_mode=rawpy.HighlightMode.Blend,
            )
        img = rgb16.astype(np.float32) / 65535.0
    else:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.clip(img, 0, 1)


def _apply_warmth(img: np.ndarray, temp: float = 0.07) -> np.ndarray:
    r_gain = 1.0 + temp
    b_gain = 1.0 - temp
    gains = np.array([r_gain, 1.0, b_gain], dtype=np.float32)
    out = img * gains
    gray_in = img.mean(axis=2, keepdims=True) + 1e-6
    gray_out = out.mean(axis=2, keepdims=True) + 1e-6
    out *= (gray_in / gray_out)  # keep mid-gray stable
    return np.clip(out, 0, 1)


def _tone_curve(img: np.ndarray, shadows: float = 0.08, highlights: float = 0.12, mid_contrast: float = 0.10) -> np.ndarray:
    x = np.clip(img, 0, 1)
    shadow_mask = 1.0 - x
    x = x + shadows * (shadow_mask ** 2)           # lift shadows
    x = x / (1.0 + highlights * x)                 # compress highlights
    c = mid_contrast
    x = ((1 + c) * (x - 0.5)) / (1 + c * abs(x - 0.5)) + 0.5  # midtone contrast
    return np.clip(x, 0, 1)


def _local_contrast(img: np.ndarray, radius: int = 35, amount: float = 0.22) -> np.ndarray:
    lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    blur = cv2.GaussianBlur(L, (0, 0), radius)
    detail = L - blur
    L2 = np.clip(L + amount * detail, 0, 255)
    lab2 = np.stack([L2, a, b], axis=-1).astype(np.uint8)
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return np.clip(out, 0, 1)


def _selective_saturation(img: np.ndarray, blue_scale: float = 0.90, red_scale: float = 1.06, global_sat: float = 1.03) -> np.ndarray:
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue_mask = ((h >= 85) & (h <= 140)).astype(np.float32)              # cyan/blue
    red_mask = (((h <= 10) | (h >= 170))).astype(np.float32)             # red (skin accents)
    s = np.clip(s * (global_sat + blue_mask * (blue_scale - 1.0) + red_mask * (red_scale - 1.0)), 0, 255)
    hsv2 = np.stack([h, s, v], axis=-1).astype(np.uint8)
    out = cv2.cvtColor(hsv2, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    return np.clip(out, 0, 1)


def _vignette(img: np.ndarray, strength: float = 0.12) -> np.ndarray:
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    ry, rx = h / 1.3, w / 1.3
    mask = ((x - cx) ** 2) / (rx ** 2) + ((y - cy) ** 2) / (ry ** 2)
    mask = np.clip(mask, 0, 1)
    mask = 1 - strength * (mask ** 2)
    return np.clip(img * mask[..., None], 0, 1)


def apply_beach_engagement_preset(
    img: np.ndarray,
    warmth: float = 0.08,
    shadows: float = 0.10,
    highlights: float = 0.18,
    mid_contrast: float = 0.12,
    clarity_radius: int = 35,
    clarity_amount: float = 0.22,
    blue_sat: float = 0.90,
    red_sat: float = 1.06,
    global_sat: float = 1.03,
    vignette_strength: float = 0.12,
) -> np.ndarray:
    out = img.copy()
    out = _tone_curve(out, shadows=shadows, highlights=highlights, mid_contrast=mid_contrast)
    out = _apply_warmth(out, temp=warmth)
    out = _local_contrast(out, radius=clarity_radius, amount=clarity_amount)
    out = _selective_saturation(out, blue_scale=blue_sat, red_scale=red_sat, global_sat=global_sat)
    out = _vignette(out, strength=vignette_strength)
    return np.clip(out, 0, 1)


def auto_edit(img: np.ndarray, target_white: float = 0.92) -> np.ndarray:
    # Normalize overall exposure first using the 99.5th percentile luminance as a guide
    y = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    p = np.percentile(y, 99.5)
    scale = 1.0 if p == 0 else min(1.5, target_white / p)
    base = np.clip(img * scale, 0, 1)
    return apply_beach_engagement_preset(base)


def process_file(input_path: str, output_path: Optional[str] = None, auto: bool = True) -> str:
    img = _read_image_any(input_path)
    edited = auto_edit(img) if auto else apply_beach_engagement_preset(img)
    out_path = output_path or (os.path.splitext(input_path)[0] + "_edited.jpg")
    cv2.imwrite(
        out_path,
        cv2.cvtColor((np.clip(edited, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
    )
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Path to .CR3 or .JPG")
    ap.add_argument("-o", "--output", help="Output JPG path")
    ap.add_argument("--no-auto", action="store_true", help="Disable auto exposure normalization")
    args = ap.parse_args()
    out = process_file(args.input, args.output, auto=(not args.no_auto))
    print("Wrote:", out)
