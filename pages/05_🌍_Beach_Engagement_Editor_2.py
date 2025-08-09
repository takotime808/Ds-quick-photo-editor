# Copyright (c) 2025 takotime808
import streamlit as st
from PIL import Image
from io import BytesIO

from sunset_edit import enhance_sunset

st.set_page_config(page_title="Sunset Beach Engagement Editor")

# Hide streamlit footer 
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.title("Sunset Beach Engagement Photo Editor")

uploaded = st.file_uploader(
    "Upload a beach engagement photo", type=["jpg", "jpeg", "png"]
)

if uploaded:
    original = Image.open(uploaded)
    st.image(original, caption="Original", use_column_width=True)

    edited = enhance_sunset(original)
    st.image(edited, caption="Edited", use_column_width=True)

    buffer = BytesIO()
    edited.save(buffer, format="PNG")
    st.download_button(
        "Download edited image", buffer.getvalue(), "edited.png", "image/png"
    )
else:
    st.info("Upload an image to start editing.")