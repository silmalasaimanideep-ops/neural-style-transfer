# test_app.py
import streamlit as st

st.title("Streamlit test — hello 👋")
st.write("If you see this, Streamlit is working.")
if st.button("Ping"):
    st.write("Pong — UI is responsive!")
