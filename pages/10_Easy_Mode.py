# Copyright (c) 2025 takotime808
"""Streamlit page for automatically editing beach engagement photos taken around sunset."""

from __future__ import annotations

import io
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
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    Lp = L / (1.0 + L)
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
# Auto edit pipeline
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
    arr = gray_world_white_balance(arr, strength=wb_strength)
    arr = exposure_ev(arr, ev=ev)
    arr = reinhard_highlight_compression(arr, strength=hl_compress)
    arr = warm_filter(arr, strength=warm_strength)
    arr = shadows_highlights(arr, shadows_lift=sh_lift, highlights_rolloff=hl_roll)
    arr = vibrance(arr, amount=vibrance_amt)
    arr = gamma_correct(arr, gamma=gamma)

    out = _from_np(arr)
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
# Easy Mode (auto settings)
# -----------------------------
DEFAULTS = {
    "ev": 0.0, "gamma": 1.00, "hl_compress": 0.35, "sh_lift": 0.10, "hl_roll": 0.12,
    "wb_strength": 0.6, "warm_strength": 0.35, "vibrance_amt": 0.20, "color_boost": 1.10,
    "contrast_boost": 1.08, "brightness_boost": 1.02, "clarity_amt": 0.25,
}

def _init_defaults():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)

def analyze_for_easy_mode(img: Image.Image) -> dict:
    """Suggest safe, natural settings from image statistics."""
    arr = _to_np(img)
    # luminance & saturation stats
    L = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    p5, p50, p95, p99 = np.percentile(L, [5, 50, 95, 99])
    maxc = arr.max(axis=-1)
    minc = arr.min(axis=-1)
    sat = (maxc - minc) / (maxc + 1e-6)
    s_med = float(np.median(sat))

    # channel balance (R-B warmness)
    rb_delta = float(arr[..., 0].mean() - arr[..., 2].mean())

    # EV suggestion: pull back if bright
    ev = 0.0
    if p99 > 0.95:
        ev = -min(1.2, (p99 - 0.90) / 0.10 * 0.8)  # up to ~ -1.2 EV
    elif p50 < 0.30 and p95 < 0.85:
        ev = min(0.6, (0.35 - p50) * 1.0)  # gently brighten dark frames

    # Highlight compression proportional to brightness tail
    hl_compress = float(np.clip((p95 - 0.75) * 1.2, 0.0, 1.0))
    hl_compress = max(hl_compress, 0.25 if p99 > 0.9 else 0.15)

    # Rolloff mirrors compression lightly
    hl_roll = float(np.clip(hl_compress * 0.4, 0.0, 0.6))

    # Shadows lift if deep shadows
    sh_lift = float(np.clip((0.12 - p5) * 1.8, 0.0, 0.35))

    # Gamma: recover mids if we pulled exposure down
    gamma = 1.00 if ev >= -0.2 else float(np.clip(1.00 + (-ev) * 0.4, 1.0, 1.6))

    # White balance always a bit, warmth if not already warm
    wb_strength = 0.7
    warm_strength = float(np.clip(0.45 - rb_delta * 1.8, 0.10, 0.55))

    # Vibrance: more if under-saturated
    vibrance_amt = float(np.clip(0.35 - s_med * 0.25, 0.05, 0.35))

    # Global tweaks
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

def _apply_easy_mode(img: Image.Image):
    """Compute auto settings and push into session_state."""
    suggested = analyze_for_easy_mode(img)
    for k, v in suggested.items():
        st.session_state[k] = v
    st.success("✨ Easy Mode applied")

def _reset_settings():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.info("↩️ Settings reset")


# -----------------------------
# Streamlit App
# -----------------------------
def main() -> None:
    # Hide chrome
    st.markdown(
        """
        <style>#MainMenu{visibility:hidden;} footer{visibility:hidden;}</style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Beach Engagement Photo Editor")

    # Uploader at the top so Easy Mode can use it
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

    # Top-row controls: Easy Mode + Reset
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

    # Sidebar sliders (bound to session_state)
    with st.sidebar:
        st.header("Controls")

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
        edited = auto_edit_safe(
            original,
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
