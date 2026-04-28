import streamlit as st
import pandas as pd
import re

from langchain_community.llms import Ollama
from langchain_classic.chains import create_sql_query_chain
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool

from db import db
from rag import create_retriever


def clean_sql_query(query: str) -> str:
    query = query.strip()
    query = query.replace("```sql", "").replace("```", "")
    if query.lower().startswith("sql"):
        query = query[3:]
    return query.strip()


st.set_page_config(page_title="Chat with Database", layout="wide")
st.title("💬 Chat with Your Database (RAG + SQL)")


llm = Ollama(model="gemma3", temperature=0)
write_query = create_sql_query_chain(llm, db)
execute_query = QuerySQLDataBaseTool(db=db)


@st.cache_resource
def get_retriever():
    return create_retriever()

retriever = get_retriever()


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])


user_input = st.chat_input("Ask a question about your data...")

if user_input:
    st.chat_message("user").write(user_input)
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    try:
        context_docs = retriever.invoke(user_input)
        context = "\n".join([doc.page_content for doc in context_docs])

        final_prompt = f"""
You are a MySQL expert.

Use ONLY the dataset below:
{context}

Rules:
- Return ONLY raw SQL
- No explanation
- No markdown formatting
- Use correct table and column names

Question:
{user_input}
"""

        sql_query = write_query.invoke({
            "question": final_prompt
        })

        cleaned_sql = clean_sql_query(sql_query)

        result = execute_query.invoke(cleaned_sql)

        try:
            df = pd.DataFrame(result)
        except:
            df = None

        st.chat_message("assistant").write(f"""
            🧾 SQL Query:
            ```sql
            {cleaned_sql}
            ```
            """)

        if df is not None and not df.empty:
            st.dataframe(df)
        else:
            st.write(result)

        st.session_state.messages.append({
            "role": "assistant",
            "content": cleaned_sql
        })

        with st.expander("🔍 Retrieved Context"):
            for doc in context_docs:
                st.write(doc.page_content)

    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        st.chat_message("assistant").write(error_msg)
        st.session_state.messages.append({
            "role": "assistant",
            "content": error_msg
        })
