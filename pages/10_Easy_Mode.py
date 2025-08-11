# Copyright (c) 2025 takotime808
"""Streamlit page for automatically editing beach engagement photos taken around sunset.
Features:
- Easy Mode: auto-level horizon + auto settings based on image stats
- Robust tone mapping to avoid overexposure (highlight compression, EV + gamma)
- Auto white balance, warmth, vibrance, shadows/highlights, clarity
- Sidebar sliders bound to session_state
- Download as PNG or JPEG (preserve EXIF for JPEG)
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Tuple, Optional, Dict

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import streamlit as st


# -----------------------------
# Image helpers (numpy <-> PIL)
# -----------------------------
def _to_np(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img).astype(np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)

def _from_np(arr: np.ndarray) -> Image.Image:
    arr8 = np.clip(np.round(arr * 255), 0, 255).astype(np.uint8)
    return Image.fromarray(arr8)


# -----------------------------
# Core adjustments
# -----------------------------
def gray_world_white_balance(arr: np.ndarray, strength: float = 1.0) -> np.ndarray:
    if strength <= 0:
        return arr
    eps = 1e-6
    means = arr.reshape(-1, 3).mean(axis=0) + eps
    mean_gray = means.mean()
    gains = mean_gray / means
    gains = (1.0 - strength) * np.ones_like(gains) + strength * gains
    out = arr * gains[None, None, :]
    return np.clip(out, 0.0, 1.0)

def exposure_ev(arr: np.ndarray, ev: float) -> np.ndarray:
    if abs(ev) < 1e-6:
        return arr
    factor = 2.0 ** ev
    return np.clip(arr * factor, 0.0, 1.0)

def gamma_correct(arr: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-6:
        return arr
    gamma = max(0.1, min(5.0, gamma))
    return np.clip(arr ** (1.0 / gamma), 0.0, 1.0)

def reinhard_highlight_compression(arr: np.ndarray, strength: float = 0.3) -> np.ndarray:
    if strength <= 0:
        return arr
    # luminance approx (Rec. 709)
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    Lp = L / (1.0 + L)                    # compressed luminance
    L_mix = (1 - strength) * L + strength * Lp + 1e-6
    scale = (L_mix / (L + 1e-6))[..., None]
    out = np.clip(arr * scale, 0.0, 1.0)
    return out

def vibrance(arr: np.ndarray, amount: float = 0.2) -> np.ndarray:
    if abs(amount) < 1e-6:
        return arr
    rgb = np.clip(arr, 0, 1)
    maxc = rgb.max(axis=-1)
    minc = rgb.min(axis=-1)
    s = (maxc - minc) / (maxc + 1e-6)
    boost = amount * (1.0 - s)
    s_new = np.clip(s + boost, 0.0, 1.0)

    gray = np.mean(rgb, axis=-1, keepdims=True)
    direction = rgb - gray
    mag = np.linalg.norm(direction, axis=-1, keepdims=True) + 1e-6
    dir_unit = direction / mag
    sat_mag = (s[..., None]) * mag
    scale = (s_new / (s + 1e-6))[..., None]
    new_rgb = np.clip(gray + dir_unit * sat_mag * scale, 0.0, 1.0)
    return np.clip(new_rgb, 0.0, 1.0)

def shadows_highlights(arr: np.ndarray, shadows_lift: float = 0.1, highlights_rolloff: float = 0.1) -> np.ndarray:
    if shadows_lift <= 0 and highlights_rolloff <= 0:
        return arr
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    shadow_mask = 1.0 - np.clip(L * 1.5, 0.0, 1.0)
    highlight_mask = np.clip((L - 0.5) * 2.0, 0.0, 1.0)
    out = arr.copy()
    if shadows_lift > 0:
        out = out + (shadows_lift * shadow_mask[..., None] * 0.5)
    if highlights_rolloff > 0:
        out = out - (highlights_rolloff * highlight_mask[..., None] * 0.5)
    return np.clip(out, 0.0, 1.0)

def warm_filter(arr: np.ndarray, strength: float = 0.4) -> np.ndarray:
    if strength <= 0:
        return arr
    r_gain = 1.0 + 0.15 * strength
    g_gain = 1.0 + 0.05 * strength
    b_gain = 1.0 - 0.08 * strength
    gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)
    out = arr * gains[None, None, :]
    return np.clip(out, 0.0, 1.0)

def clarity_unsharp(img: Image.Image, radius: float = 1.5, amount: float = 0.6, threshold: int = 2) -> Image.Image:
    if amount <= 0 or radius <= 0:
        return img
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=int(amount * 200), threshold=threshold))


# -----------------------------
# Auto edit pipeline (safer)
# -----------------------------
def auto_edit_safe(image: Image.Image,
                   wb_strength: float,
                   warm_strength: float,
                   ev: float,
                   gamma: float,
                   hl_compress: float,
                   vibrance_amt: float,
                   sh_lift: float,
                   hl_roll: float,
                   color_boost: float,
                   contrast_boost: float,
                   brightness_boost: float,
                   clarity_amt: float) -> Image.Image:

    arr = _to_np(image)

    # Order matters: WB -> EV -> highlight compression -> tone/color tweaks
    arr = gray_world_white_balance(arr, strength=wb_strength)
    arr = exposure_ev(arr, ev=ev)
    arr = reinhard_highlight_compression(arr, strength=hl_compress)
    arr = warm_filter(arr, strength=warm_strength)
    arr = shadows_highlights(arr, shadows_lift=sh_lift, highlights_rolloff=hl_roll)
    arr = vibrance(arr, amount=vibrance_amt)
    arr = gamma_correct(arr, gamma=gamma)

    out = _from_np(arr)

    # Gentle global tweaks
    if abs(color_boost - 1.0) > 1e-3:
        out = ImageEnhance.Color(out).enhance(color_boost)
    if abs(contrast_boost - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast_boost)
    if abs(brightness_boost - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(brightness_boost)
    if clarity_amt > 0:
        out = clarity_unsharp(out, radius=1.2, amount=clarity_amt, threshold=2)

    return out


# -----------------------------
# Horizon leveling (Easy Mode)
# -----------------------------
def _grayscale(arr: np.ndarray) -> np.ndarray:
    return (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]).astype(np.float32)

def _box_blur(gray: np.ndarray, k: int = 3) -> np.ndarray:
    if k <= 1:
        return gray
    pad = k // 2
    g = np.pad(gray, pad, mode="edge")
    # vertical blur
    tmp = np.cumsum(g, axis=0)
    tmp = tmp[k:, :] - tmp[:-k, :]
    tmp = tmp / k
    tmp = np.pad(tmp, ((pad, pad), (0, 0)), mode="edge")
    # horizontal blur
    tmp2 = np.cumsum(tmp, axis=1)
    tmp2 = tmp2[:, k:] - tmp2[:, :-k]
    tmp2 = tmp2 / k
    tmp2 = np.pad(tmp2, ((0, 0), (pad, pad)), mode="edge")
    return tmp2

def _sobel(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    kx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -2, -1],
                   [ 0,  0,  0],
                   [ 1,  2,  1]], dtype=np.float32)
    g = np.pad(gray, 1, mode="edge")
    H, W = gray.shape
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    # Simple loops; fast enough for typical photos
    for i in range(H):
        for j in range(W):
            patch = g[i:i+3, j:j+3]
            gx[i, j] = np.sum(patch * kx)
            gy[i, j] = np.sum(patch * ky)
    return gx, gy

def detect_horizon_angle_deg(img: Image.Image, search_deg: float = 12.0) -> float:
    """Estimate horizon tilt angle in degrees (positive means image is tilted and needs CCW rotate)."""
    arr = _to_np(img)
    gray = _grayscale(arr)
    gray = _box_blur(gray, k=5)

    gx, gy = _sobel(gray)
    mag = np.hypot(gx, gy)

    grad_deg = np.degrees(np.arctan2(gy, gx))
    line_deg = grad_deg - 90.0
    line_deg = (line_deg + 90) % 180 - 90  # wrap to [-90, 90]

    H, W = gray.shape
    y0, y1 = int(H * 0.30), int(H * 0.70)
    mag_band = mag[y0:y1, :]
    ang_band = line_deg[y0:y1, :]

    thresh = np.percentile(mag_band, 90)  # top 10% edges
    mask = (mag_band >= thresh) & (np.abs(ang_band) <= search_deg)
    if not np.any(mask):
        return 0.0

    angles = ang_band[mask]
    weights = mag_band[mask]
    a_med = np.median(angles)
    dev = np.abs(angles - a_med)
    keep = dev <= np.percentile(dev, 80)
    if not np.any(keep):
        return float(np.clip(a_med, -search_deg, search_deg))

    ang = np.average(angles[keep], weights=weights[keep])
    return float(np.clip(ang, -search_deg, search_deg))

def level_horizon_and_crop(img: Image.Image) -> Tuple[Image.Image, float]:
    """Rotate by -angle to level the horizon and crop to original frame (expand=False)."""
    angle = detect_horizon_angle_deg(img)
    if abs(angle) < 0.2:
        return img, 0.0
    leveled = img.rotate(-angle, resample=Image.BICUBIC, expand=False)
    return leveled, angle


# -----------------------------
# Easy Mode (auto settings)
# -----------------------------
DEFAULTS: Dict[str, float] = {
    "ev": 0.0, "gamma": 1.00, "hl_compress": 0.35, "sh_lift": 0.10, "hl_roll": 0.12,
    "wb_strength": 0.6, "warm_strength": 0.35, "vibrance_amt": 0.20, "color_boost": 1.10,
    "contrast_boost": 1.08, "brightness_boost": 1.02, "clarity_amt": 0.25,
}

def _init_defaults():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.session_state.setdefault("use_leveled", False)

def analyze_for_easy_mode(img: Image.Image) -> Dict[str, float]:
    """Suggest safe, natural settings from image statistics."""
    arr = _to_np(img)
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    p5, p50, p95, p99 = np.percentile(L, [5, 50, 95, 99])

    maxc = arr.max(axis=-1)
    minc = arr.min(axis=-1)
    sat = (maxc - minc) / (maxc + 1e-6)
    s_med = float(np.median(sat))

    rb_delta = float(arr[..., 0].mean() - arr[..., 2].mean())

    ev = 0.0
    if p99 > 0.95:
        ev = -min(1.2, (p99 - 0.90) / 0.10 * 0.8)
    elif p50 < 0.30 and p95 < 0.85:
        ev = min(0.6, (0.35 - p50) * 1.0)

    hl_compress = float(np.clip((p95 - 0.75) * 1.2, 0.0, 1.0))
    hl_compress = max(hl_compress, 0.25 if p99 > 0.9 else 0.15)

    hl_roll = float(np.clip(hl_compress * 0.4, 0.0, 0.6))
    sh_lift = float(np.clip((0.12 - p5) * 1.8, 0.0, 0.35))
    gamma = 1.00 if ev >= -0.2 else float(np.clip(1.00 + (-ev) * 0.4, 1.0, 1.6))

    wb_strength = 0.7
    warm_strength = float(np.clip(0.45 - rb_delta * 1.8, 0.10, 0.55))
    vibrance_amt = float(np.clip(0.35 - s_med * 0.25, 0.05, 0.35))

    color_boost = float(np.clip(1.05 + (0.25 - s_med) * 0.5, 0.98, 1.18))
    contrast_boost = float(np.clip(1.04 + (0.55 - p50) * 0.3, 0.98, 1.18))
    brightness_boost = float(np.clip(1.00 + (0.35 - p50) * 0.25, 0.90, 1.08))
    clarity_amt = 0.22

    return {
        "ev": ev, "gamma": gamma, "hl_compress": hl_compress, "sh_lift": sh_lift, "hl_roll": hl_roll,
        "wb_strength": wb_strength, "warm_strength": warm_strength, "vibrance_amt": vibrance_amt,
        "color_boost": color_boost, "contrast_boost": contrast_boost, "brightness_boost": brightness_boost,
        "clarity_amt": clarity_amt,
    }

def _put_img_to_state(key: str, img: Image.Image):
    b = io.BytesIO()
    img.save(b, format="PNG")
    st.session_state[key] = b.getvalue()

def _get_img_from_state(key: str) -> Optional[Image.Image]:
    if key not in st.session_state:
        return None
    return Image.open(io.BytesIO(st.session_state[key])).convert("RGB")

def _apply_easy_mode(img: Image.Image):
    leveled, angle = level_horizon_and_crop(img)
    _put_img_to_state("leveled_img_bytes", leveled)
    st.session_state["use_leveled"] = True
    suggested = analyze_for_easy_mode(leveled)
    for k, v in suggested.items():
        st.session_state[k] = v
    st.success(f"✨ Easy Mode applied (leveled horizon by {angle:+.1f}°)")

def _reset_settings():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state["use_leveled"] = False
    if "leveled_img_bytes" in st.session_state:
        del st.session_state["leveled_img_bytes"]
    st.info("↩️ Settings reset")


# -----------------------------
# Streamlit App
# -----------------------------
def main() -> None:
    # Hide Streamlit chrome
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Beach Engagement Photo Editor")

    # Uploader first so Easy Mode can use it
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

    # Top controls
    c1, c2, c3 = st.columns([1, 1, 6])
    with c1:
        easy_click = st.button("✨ Easy Mode (Auto)", use_container_width=True)
    with c2:
        reset_click = st.button("↩️ Reset", use_container_width=True)

    _init_defaults()

    if uploaded is not None and easy_click:
        original_peek = Image.open(uploaded).convert("RGB")
        _apply_easy_mode(original_peek)
        st.experimental_rerun()
    elif easy_click:
        st.warning("Upload an image first, then click ✨ Easy Mode.")

    if reset_click:
        _reset_settings()
        st.experimental_rerun()

    st.write("Upload a sunset photo and fine-tune the edit. Defaults avoid over-exposed skies 🌅.")

    # Sidebar controls (bound to session_state)
    with st.sidebar:
        st.header("Controls")
        st.checkbox("Use leveled crop (auto-horizon)", key="use_leveled")

        st.subheader("Exposure & Tone")
        st.slider("Exposure (EV)", -1.5, 1.5, key="ev")
        st.slider("Gamma", 0.6, 2.2, key="gamma")
        st.slider("Highlight Compression", 0.0, 1.0, key="hl_compress")
        st.slider("Shadows Lift", 0.0, 1.0, key="sh_lift")
        st.slider("Highlights Rolloff", 0.0, 1.0, key="hl_roll")

        st.subheader("Color")
        st.slider("Auto White Balance", 0.0, 1.0, key="wb_strength")
        st.slider("Warmth", 0.0, 1.0, key="warm_strength")
        st.slider("Vibrance", -1.0, 1.0, key="vibrance_amt")
        st.slider("Color Boost (saturation)", 0.5, 1.8, key="color_boost")

        st.subheader("Global Tweaks")
        st.slider("Contrast", 0.7, 1.6, key="contrast_boost")
        st.slider("Brightness", 0.7, 1.4, key="brightness_boost")
        st.slider("Clarity (local contrast)", 0.0, 1.0, key="clarity_amt")

        st.caption("Tip: If skies look hot, lower EV and/or raise Highlight Compression.")

    if uploaded is not None:
        original = Image.open(uploaded).convert("RGB")
        base_img = _get_img_from_state("leveled_img_bytes") if st.session_state["use_leveled"] else original

        edited = auto_edit_safe(
            base_img,
            wb_strength=st.session_state["wb_strength"],
            warm_strength=st.session_state["warm_strength"],
            ev=st.session_state["ev"],
            gamma=st.session_state["gamma"],
            hl_compress=st.session_state["hl_compress"],
            vibrance_amt=st.session_state["vibrance_amt"],
            sh_lift=st.session_state["sh_lift"],
            hl_roll=st.session_state["hl_roll"],
            color_boost=st.session_state["color_boost"],
            contrast_boost=st.session_state["contrast_boost"],
            brightness_boost=st.session_state["brightness_boost"],
            clarity_amt=st.session_state["clarity_amt"],
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(original, use_column_width=True)
        with col2:
            st.subheader("Edited" + (" (leveled)" if st.session_state["use_leveled"] else ""))
            st.image(edited, use_column_width=True)

            # --- Download options ---
            out_fmt = st.selectbox("Download format", ["PNG", "JPEG"], index=0)
            jpeg_quality = 95
            exif = original.info.get("exif", b"")
            buf = io.BytesIO()
            file_stem = Path(uploaded.name).stem
            if out_fmt == "PNG":
                edited.save(buf, format="PNG")
                file_name = f"{file_stem}_edited.png"
                mime = "image/png"
            else:
                edited.save(buf, format="JPEG", quality=jpeg_quality, subsampling=1, optimize=True, exif=exif)
                file_name = f"{file_stem}_edited.jpg"
                mime = "image/jpeg"
            st.download_button(
                label="📥 Download Edited Photo",
                data=buf.getvalue(),
                file_name=file_name,
                mime=mime,
            )
    else:
        st.info("Upload a JPG or PNG to begin.")


if __name__ == "__main__":
    main()
