"""Community Cloud entry point. Keep app.py for local development."""
import hmac
import runpy
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Chat with your database")
try:
    password = st.secrets.get("APP_PASSWORD", "")
    api_key = st.secrets.get("OPENROUTER_API_KEY", "")
except FileNotFoundError:
    password = api_key = ""

if not password or not api_key:
    st.error("Hosting setup incomplete. Configure APP_PASSWORD and OPENROUTER_API_KEY in Streamlit secrets.")
    st.stop()

if not st.session_state.get("authenticated", False):
    st.title("Chat with your database")
    with st.form("login", clear_on_submit=True):
        entered = st.text_input("Demo password", type="password")
        if st.form_submit_button("Sign in"):
            if hmac.compare_digest(entered.encode(), password.encode()):
                st.session_state.authenticated = True
                st.rerun()
            st.error("Incorrect password.")
    st.stop()

if st.sidebar.button("Sign out"):
    st.session_state.clear()
    st.rerun()

runpy.run_path(str(Path(__file__).with_name("app.py")), init_globals={"HOSTED": True})
