# Copyright (c) 2025 takotime808
import streamlit as st
from PIL import Image, ImageEnhance
from io import BytesIO

st.set_page_config(layout="wide", page_title="Sunset Beach Engagement Editor")

# Hide streamlit footer 
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.write("## Sunset Beach Engagement Photo Editor")
st.write(":ocean: Upload a photo to automatically enhance warm sunset tones for your engagement shots.")
st.sidebar.write("## Upload and download :gear:")


def convert_image(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG")
    byte_im = buf.getvalue()
    return byte_im


def enhance_sunset(img: Image.Image) -> Image.Image:
    """Warm the image and boost contrast for sunset beach photos."""
    image = img.convert("RGB")
    r, g, b = image.split()
    r = r.point(lambda i: min(255, int(i * 1.1)))
    b = b.point(lambda i: int(i * 0.9))
    image = Image.merge("RGB", (r, g, b))
    image = ImageEnhance.Brightness(image).enhance(1.1)
    image = ImageEnhance.Contrast(image).enhance(1.2)
    image = ImageEnhance.Color(image).enhance(1.3)
    return image


col1, col2 = st.columns(2)

uploaded = st.sidebar.file_uploader("Upload a photo", type=["png", "jpg", "jpeg"])

if uploaded:
    original = Image.open(uploaded)
    col1.write("Original Photo")
    col1.image(original, use_column_width=True)

    edited = enhance_sunset(original)
    col2.write("Edited Photo")
    col2.image(edited, use_column_width=True)

    st.sidebar.download_button(
        "Download edited image",
        convert_image(edited),
        "sunset_engagement.jpg",
        "image/jpeg",
    )
else:
    st.write("Upload a beach engagement photo taken around sunset to see the automatic enhancements.")