import streamlit as st

from src.rag_pipeline import run_rag_pipeline


st.set_page_config(
    page_title="Nexus AI Knowledge Workspace",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Nexus")
st.subheader("AI Knowledge & Research Workspace")

st.write(
    "Ask questions about your knowledge base. "
    "The RAG pipeline is currently under development."
)

query = st.text_input(
    "Enter your question",
    placeholder="What would you like to know?"
)

if st.button("Ask Nexus"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:
        result = run_rag_pipeline(query)

        if result["status"] == "success":

            st.success(result["message"])

            st.write("**Your query:**")
            st.write(result["query"])

            st.write("**Retrieved chunks:**")
            st.write(result["retrieved_chunks"])

            st.info("LLM answer generation will be implemented later.")

        else:
            st.error(result["message"])