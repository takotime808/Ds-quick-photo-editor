# Copyright (c) 2025 takotime808
"""Streamlit tab example."""
import streamlit as st

st.set_page_config(
    page_title = "tabs",
    page_icon="🧊",
)

# Hide streamlit footer 
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

st.markdown("This is just a landing page. Click a page in the left sidebar or try [this site.](https://takotime808-streamlit-computational-photograp-main-page--kjkofw.streamlit.app/)")

st.markdown("The ones on the left were made for you today. Try them out.")