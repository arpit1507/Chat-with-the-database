import os
import streamlit as st

from db import execute, propose, screen
from rag import Retriever, catalog, embed

hosted = globals().get("HOSTED", False)
if not hosted:
    st.set_page_config(page_title="Chat with your database")
st.title("Chat with your database")
source = "Demo" if hosted else st.sidebar.radio("Database", ["Demo", "MySQL"])
mode = st.sidebar.radio("Schema search", ["hybrid", "dense", "bm25"])
st.caption("Ask for counts, averages, totals, minima or maxima with one optional group. "
           "Exclude personal details. Review the SQL carefully for omitted conditions.")
st.sidebar.write("Available tables", list(catalog()))


@st.cache_resource
def index(use_embeddings):
    return Retriever(catalog(), embed if use_embeddings else None)


state = st.session_state
if state.get("settings") != (source, mode):
    state.settings = (source, mode)
    state.pop("pending", None)
    state.history = []

for question, sql, rows in state.history:
    st.chat_message("user").text(question)
    with st.chat_message("assistant"):
        st.code(sql, language="sql")
        st.dataframe(rows)

st.caption("OpenRouter and its providers receive screened questions and schema metadata before SQL approval. API charges may apply.")
if not os.getenv("OPENROUTER_API_KEY", "").strip():
    st.warning("Set OPENROUTER_API_KEY in .env and restart Streamlit to enable queries.")
    st.stop()

question = st.chat_input("Average cholesterol by sex", disabled="pending" in state)
if question:
    try:
        clean = screen(question)
        proposal, hits = propose(clean, index(mode != "bm25"), mode)
        state.pending = (clean, proposal, hits)
        st.rerun()
    except ValueError:
        st.warning("Request blocked or unsupported. Try a simple aggregate without identifiers.")
    except Exception:
        st.error("Could not generate a plan. Check OpenRouter access, model IDs and credits.")

if "pending" in state:
    clean, proposal, hits = state.pending
    st.text(clean)
    st.write("Retrieved tables and rank scores", dict(hits))
    st.subheader(f"Review query for {source}")
    st.code(proposal.sql, language="sql")
    yes, no = st.columns(2)
    if no.button("Reject"):
        del state.pending
        st.rerun()
    if yes.button("Approve and run", type="primary"):
        del state.pending
        try:
            rows = execute(proposal, source, approved=True)
            state.history = (state.history + [(clean, proposal.sql, rows)])[-10:]
            st.rerun()
        except Exception:
            st.error("Query failed. Check database access and schema.")
            if st.button("Reset"):
                st.rerun()
