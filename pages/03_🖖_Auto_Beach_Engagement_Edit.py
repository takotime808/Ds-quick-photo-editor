# Copyright (c) 2025 takotime808
"""Streamlit page for automatically editing beach engagement photos taken around sunset."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance
import streamlit as st
import io  # <-- Added for in-memory file handling


def _apply_warm_filter(image: Image.Image) -> Image.Image:
    """Add a subtle warm tone by boosting reds and reducing blues."""
    arr = np.asarray(image).astype(np.int16)
    r = np.clip(arr[:, :, 0] + 30, 0, 255)
    g = np.clip(arr[:, :, 1] + 10, 0, 255)
    b = np.clip(arr[:, :, 2] - 10, 0, 255)
    warm = np.stack([r, g, b], axis=2).astype(np.uint8)
    return Image.fromarray(warm)


def auto_edit(image: Image.Image) -> Image.Image:
    """Automatically enhance a beach engagement photo."""
    img = _apply_warm_filter(image)
    img = ImageEnhance.Color(img).enhance(1.2)
    img = ImageEnhance.Contrast(img).enhance(1.1)
    img = ImageEnhance.Brightness(img).enhance(1.05)
    return img


def main() -> None:
    # Hide streamlit footer 
    hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """
    st.markdown(hide_streamlit_style, unsafe_allow_html=True)

    st.title("Beach Engagement Photo Editor")
    st.write(
        "Upload a beach engagement photo taken around sunset and the app will "
        "automatically enhance the image."
    )

    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        original = Image.open(uploaded).convert("RGB")
        edited = auto_edit(original)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(original, use_column_width=True)
        with col2:
            st.subheader("Edited")
            st.image(edited, use_column_width=True)

            # Convert edited image to bytes for download
            buf = io.BytesIO()
            edited.save(buf, format="PNG")
            byte_im = buf.getvalue()

            st.download_button(
                label="📥 Download Edited Photo",
                data=byte_im,
                file_name="edited_photo.png",
                mime="image/png"
            )


if __name__ == "__main__":
    main()
