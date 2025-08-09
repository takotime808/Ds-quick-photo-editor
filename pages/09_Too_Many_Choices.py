# Copyright (c) 2025 takotime808
"""Streamlit page for automatically editing beach engagement photos taken around sunset."""

from __future__ import annotations

import io
import os
from pathlib import Path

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
    """Gray-world WB: scale channels so their means match the global mean."""
    if strength <= 0:
        return arr
    eps = 1e-6
    means = arr.reshape(-1, 3).mean(axis=0) + eps
    mean_gray = means.mean()
    gains = mean_gray / means  # R,G,B gains
    gains = (1.0 - strength) * np.ones_like(gains) + strength * gains
    out = arr * gains[None, None, :]
    return np.clip(out, 0.0, 1.0)

def exposure_ev(arr: np.ndarray, ev: float) -> np.ndarray:
    """Exposure via EV stops: scale linear RGB by 2**EV."""
    if abs(ev) < 1e-6:
        return arr
    factor = 2.0 ** ev
    return np.clip(arr * factor, 0.0, 1.0)

def gamma_correct(arr: np.ndarray, gamma: float) -> np.ndarray:
    """Gamma (display) correction."""
    if abs(gamma - 1.0) < 1e-6:
        return arr
    gamma = max(0.1, min(5.0, gamma))
    return np.clip(arr ** (1.0 / gamma), 0.0, 1.0)

def reinhard_highlight_compression(arr: np.ndarray, strength: float = 0.3) -> np.ndarray:
    """
    Compress highlights using a simple Reinhard tonemap on luminance, then reapply color.
    strength=0 -> no compression, 1 -> strong.
    """
    if strength <= 0:
        return arr
    # luminance approx (Rec. 709)
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # Reinhard: L' = L / (1 + L)
    Lp = L / (1.0 + L)
    # Blend original and compressed luminance
    L_mix = (1 - strength) * L + strength * Lp + 1e-6
    # Preserve color ratios
    scale = (L_mix / (L + 1e-6))[..., None]
    out = np.clip(arr * scale, 0.0, 1.0)
    return out

def vibrance(arr: np.ndarray, amount: float = 0.2) -> np.ndarray:
    """
    Vibrance: increase saturation more for dull pixels, less for already saturated.
    amount in [-1, 1].
    """
    if abs(amount) < 1e-6:
        return arr
    # Convert to HSV (manual-ish)
    rgb = np.clip(arr, 0, 1)
    maxc = rgb.max(axis=-1)
    minc = rgb.min(axis=-1)
    v = maxc
    s = (maxc - minc) / (maxc + 1e-6)
    # boost factor favors low saturation
    boost = amount * (1.0 - s)
    s_new = np.clip(s + boost, 0.0, 1.0)

    # Recompute using original hue with adjusted saturation
    # Avoid heavy HSV conversion: approximate by moving towards/away from gray
    gray = np.mean(rgb, axis=-1, keepdims=True)
    direction = rgb - gray
    mag = np.linalg.norm(direction, axis=-1, keepdims=True) + 1e-6
    dir_unit = direction / mag
    # approximate current saturation magnitude
    sat_mag = (s[..., None]) * mag
    # new magnitude scales by s_new/s
    scale = (s_new / (s + 1e-6))[..., None]
    new_rgb = np.clip(gray + dir_unit * sat_mag * scale, 0.0, 1.0)
    # Keep value reasonably similar
    return np.clip(new_rgb, 0.0, 1.0)

def shadows_highlights(arr: np.ndarray, shadows_lift: float = 0.1, highlights_rolloff: float = 0.1) -> np.ndarray:
    """
    Lift shadows and roll off highlights using luminance masks.
    shadows_lift (0..1): 0 no lift, 1 strong lift
    highlights_rolloff (0..1): 0 none, 1 strong rolloff
    """
    if shadows_lift <= 0 and highlights_rolloff <= 0:
        return arr
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # Shadow mask (stronger on darker pixels)
    shadow_mask = 1.0 - np.clip(L * 1.5, 0.0, 1.0)  # 1 in deep shadows
    # Highlight mask
    highlight_mask = np.clip((L - 0.5) * 2.0, 0.0, 1.0)  # 0.5..1 -> 0..1
    out = arr.copy()
    if shadows_lift > 0:
        out = out + (shadows_lift * shadow_mask[..., None] * 0.5)  # gentle lift
    if highlights_rolloff > 0:
        out = out - (highlights_rolloff * highlight_mask[..., None] * 0.5)  # gentle rolloff
    return np.clip(out, 0.0, 1.0)

def warm_filter(arr: np.ndarray, strength: float = 0.4) -> np.ndarray:
    """Subtle warm tone: boost R slightly, reduce B slightly (in linear)."""
    if strength <= 0:
        return arr
    r_gain = 1.0 + 0.15 * strength
    g_gain = 1.0 + 0.05 * strength
    b_gain = 1.0 - 0.08 * strength
    gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)
    out = arr * gains[None, None, :]
    return np.clip(out, 0.0, 1.0)

def clarity_unsharp(img: Image.Image, radius: float = 1.5, amount: float = 0.6, threshold: int = 2) -> Image.Image:
    """Local contrast (clarity) using unsharp mask."""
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

    # Order matters: WB -> exposure -> highlight compression -> tone/color tweaks
    arr = gray_world_white_balance(arr, strength=wb_strength)
    arr = exposure_ev(arr, ev=ev)
    arr = reinhard_highlight_compression(arr, strength=hl_compress)
    arr = warm_filter(arr, strength=warm_strength)
    arr = shadows_highlights(arr, shadows_lift=sh_lift, highlights_rolloff=hl_roll)
    arr = vibrance(arr, amount=vibrance_amt)
    arr = gamma_correct(arr, gamma=gamma)

    out = _from_np(arr)

    # Global color/contrast/brightness (gentle)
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
# Streamlit App
# -----------------------------
def main() -> None:
    # Hide streamlit chrome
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
    st.write("Upload a sunset photo and fine-tune the edit. Defaults avoid over-exposed skies 🌅.")

    with st.sidebar:
        st.header("Controls")

        st.subheader("Exposure & Tone")
        ev = st.slider("Exposure (EV)", -1.5, 1.5, 0.0, 0.05)
        gamma = st.slider("Gamma", 0.6, 2.2, 1.00, 0.01)
        hl_compress = st.slider("Highlight Compression", 0.0, 1.0, 0.35, 0.01)
        sh_lift = st.slider("Shadows Lift", 0.0, 1.0, 0.10, 0.01)
        hl_roll = st.slider("Highlights Rolloff", 0.0, 1.0, 0.12, 0.01)

        st.subheader("Color")
        wb_strength = st.slider("Auto White Balance", 0.0, 1.0, 0.6, 0.05)
        warm_strength = st.slider("Warmth", 0.0, 1.0, 0.35, 0.01)
        vibrance_amt = st.slider("Vibrance", -1.0, 1.0, 0.20, 0.01)
        color_boost = st.slider("Color Boost (saturation)", 0.5, 1.8, 1.10, 0.01)

        st.subheader("Global Tweaks")
        contrast_boost = st.slider("Contrast", 0.7, 1.6, 1.08, 0.01)
        brightness_boost = st.slider("Brightness", 0.7, 1.4, 1.02, 0.01)
        clarity_amt = st.slider("Clarity (local contrast)", 0.0, 1.0, 0.25, 0.01)

        st.caption("Tip: If skies look hot, lower EV and/or raise Highlight Compression.")

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        original = Image.open(uploaded).convert("RGB")
        edited = auto_edit_safe(
            original,
            wb_strength=wb_strength,
            warm_strength=warm_strength,
            ev=ev,
            gamma=gamma,
            hl_compress=hl_compress,
            vibrance_amt=vibrance_amt,
            sh_lift=sh_lift,
            hl_roll=hl_roll,
            color_boost=color_boost,
            contrast_boost=contrast_boost,
            brightness_boost=brightness_boost,
            clarity_amt=clarity_amt,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(original, use_column_width=True)
        with col2:
            st.subheader("Edited")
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
                # Keep EXIF if available
                edited.save(buf, format="JPEG", quality=jpeg_quality, subsampling=1, optimize=True, exif=exif)
                file_name = f"{file_stem}_edited.jpg"
                mime = "image/jpeg"
            st.download_button(
                label="📥 Download Edited Photo",
                data=buf.getvalue(),
                file_name=file_name,
                mime=mime,
            )

        with st.expander("Advanced: Auto settings that avoid blown highlights"):
            st.write(
                "The edit applies **auto white balance**, gentle **EV** scaling, "
                "**highlight compression** (Reinhard), and **gamma** to keep skies under control."
            )

    else:
        st.info("Upload a JPG or PNG to begin.")


if __name__ == "__main__":
    main()
