# # Copyright (c) 2025 takotime808
"""Streamlit UI for building a photomosaic from an uploaded image using tiny, color-tinted copies of itself."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

st.set_page_config(page_title="Self Photomosaic", page_icon="🧩", layout="wide")

# -----------------------------
# Core mosaic function (adapted)
# -----------------------------
def build_self_mosaic(
    img: Image.Image,
    tiles_across: int = 100,
    tile_size: int = 24,
    alpha: float = 0.45,
    random_flip_rotate: bool = True,
    seed: int | None = 1234,
    progress_cb=None,
) -> Image.Image:
    """
    Build a photomosaic composed of small, color-tinted copies of `img`.

    Parameters
    ----------
    img : PIL.Image
        Source image (RGB recommended).
    tiles_across : int
        Number of tiles across the final mosaic.
    tile_size : int
        Size (in pixels) of each square tile (tile_size x tile_size).
    alpha : float in [0,1]
        Strength of color matching per tile (0 = no tint, 1 = fully match).
    random_flip_rotate : bool
        If True, randomly flip/rotate some tiles to add local variation.
    seed : int | None
        Random seed for reproducibility.
    progress_cb : callable | None
        progress_cb(done_tiles:int, total_tiles:int) -> None

    Returns
    -------
    PIL.Image
        The assembled mosaic image.
    """
    if seed is not None:
        random.seed(seed)

    img = img.convert("RGB")
    W, H = img.size
    aspect = H / W

    # Determine rows from aspect ratio to avoid distortion
    tiles_down = max(1, round(tiles_across * aspect))

    # "Macro" guide image: one pixel per tile gives the target tile color
    guide = img.resize((tiles_across, tiles_down), Image.BILINEAR)

    # Base tile is a small copy of the source
    base_tile = img.resize((tile_size, tile_size), Image.LANCZOS)

    # Precompute base tile stats
    base_np = np.asarray(base_tile, dtype=np.float32)  # (tile_size, tile_size, 3)
    base_mean = base_np.mean(axis=(0, 1)) + 1e-6  # avoid divide-by-zero

    # Canvas for the mosaic
    mosaic = Image.new("RGB", (tiles_across * tile_size, tiles_down * tile_size))

    total = tiles_down * tiles_across
    done = 0

    for ty in range(tiles_down):
        for tx in range(tiles_across):
            # Get the target color for this tile from the guide image
            target_r, target_g, target_b = guide.getpixel((tx, ty))
            target = np.array([target_r, target_g, target_b], dtype=np.float32)

            # Optionally add some variation to avoid obvious repetition
            tile_img = base_tile
            if random_flip_rotate:
                r = random.random()
                if r < 0.25:
                    tile_img = ImageOps.mirror(tile_img)
                elif r < 0.50:
                    tile_img = ImageOps.flip(tile_img)
                elif r < 0.75:
                    tile_img = tile_img.rotate(90, expand=False)

            tile_np = np.asarray(tile_img, dtype=np.float32)

            # Color-match strategy:
            # 1) Per-channel ratio to match means, clipped for stability
            ratio = (target + 1e-6) / base_mean
            ratio = np.clip(ratio, 0.5, 1.8)

            matched = np.clip(tile_np * ratio, 0, 255)

            # 2) Blend original and matched tile
            tinted = (1.0 - alpha) * tile_np + alpha * matched
            tinted = np.clip(tinted, 0, 255).astype(np.uint8)

            tile_out = Image.fromarray(tinted, mode="RGB")
            mosaic.paste(tile_out, (tx * tile_size, ty * tile_size))

            done += 1
            if progress_cb and (done % max(1, total // 200) == 0 or done == total):
                progress_cb(done, total)

    return mosaic


# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.title("Controls")

tiles_across = st.sidebar.slider("Tiles across", min_value=10, max_value=400, value=120, step=10)
tile_size = st.sidebar.slider("Tile size (px)", min_value=6, max_value=64, value=24, step=2)
alpha = st.sidebar.slider("Color-match strength (alpha)", min_value=0.0, max_value=1.0, value=0.45, step=0.01)
random_flip_rotate = st.sidebar.checkbox("Random flip/rotate tiles", value=True)
seed_opt = st.sidebar.text_input("Random seed (blank = random)", value="1234")

# Safety / memory guardrail
final_w = tiles_across * tile_size
# We'll compute tiles_down after we know the image aspect; for now just show width.
st.sidebar.caption(f"Estimated width: ~{final_w}px (height depends on image aspect)")

btn_build = st.sidebar.button("Build mosaic", type="primary")

# -----------------------------
# Main area
# -----------------------------
st.title("🧩 Self Photomosaic")
st.write(
    "Upload an image, tweak parameters, then build a mosaic made of tiny, color-tinted copies of the same image."
)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"])
use_camera = st.checkbox("Use camera input instead")
camera_img = None
if use_camera:
    camera_img = st.camera_input("Take a picture")

left, right = st.columns(2)

with left:
    st.subheader("Original")
    src_img = None
    if uploaded is not None:
        src_img = Image.open(uploaded).convert("RGB")
    elif camera_img is not None:
        src_img = Image.open(camera_img).convert("RGB")

    if src_img is not None:
        st.image(src_img, caption=f"{src_img.size[0]}×{src_img.size[1]}", use_column_width=True)
        # Update height estimate given real aspect
        aspect = src_img.size[1] / src_img.size[0]
        est_tiles_down = max(1, round(tiles_across * aspect))
        est_h = est_tiles_down * tile_size
        st.info(f"Estimated output size: {final_w} × {est_h} px  ({tiles_across}×{est_tiles_down} tiles)")
    else:
        st.stop()

with right:
    st.subheader("Mosaic")

    if btn_build:
        # Parse seed
        seed_val: int | None
        seed_val = None if not seed_opt.strip() else int(seed_opt.strip())

        # Progress bar and status
        progress = st.progress(0)
        status = st.empty()

        def _cb(done, total):
            progress.progress(done / total)
            status.write(f"Placing tiles… {done}/{total}")

        # Hard guard against extremely huge outputs (e.g., > 120 MP)
        aspect = src_img.size[1] / src_img.size[0]
        tiles_down = max(1, round(tiles_across * aspect))
        total_pixels = (tiles_across * tile_size) * (tiles_down * tile_size)
        if total_pixels > 140_000_000:  # ~140 MP guardrail
            st.error(
                "That output would be extremely large. Reduce **Tiles across** or **Tile size**."
            )
            st.stop()

        with st.spinner("Building mosaic…"):
            mosaic = build_self_mosaic(
                src_img,
                tiles_across=tiles_across,
                tile_size=tile_size,
                alpha=alpha,
                random_flip_rotate=random_flip_rotate,
                seed=seed_val,
                progress_cb=_cb,
            )

        status.empty()
        progress.empty()

        st.image(mosaic, caption=f"{mosaic.size[0]}×{mosaic.size[1]}", use_column_width=True)

        # Provide a download
        buf = BytesIO()
        mosaic.save(buf, format="PNG")
        buf.seek(0)
        st.download_button(
            "Download mosaic (PNG)",
            data=buf,
            file_name="mosaic.png",
            mime="image/png",
        )

# -----------------------------
# Footer
# -----------------------------
with st.expander("Tips & notes"):
    st.markdown(
        """
- Higher **Tiles across** and **Tile size** produce bigger images (and take longer).
- **Color-match strength** controls how strongly each tile is tinted to match its target patch.
- Disable **Random flip/rotate tiles** for a cleaner but more repetitive look.
- Use a fixed **Random seed** to make results reproducible.
"""
    )
