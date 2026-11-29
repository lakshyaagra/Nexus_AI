import streamlit as st

from src.rag_pipeline import run_rag_pipeline
from src.pdf_loader import extract_pdf_pages

st.set_page_config(
    page_title="Nexus AI Knowledge Workspace",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Nexus")
st.subheader("AI Knowledge & Research Workspace")

st.write(
    "Upload your Knowledge document & ask a question about your information."
)

uploaded_file=st.file_uploader(
    "Upload a Pdf File",type=["pdf"]
)

if uploaded_file is not None:
    if uploaded_file.size >20*1024*1024:
        st.error("File is too large. Maximum 20 MB is allowed.")
    else:
        pdf_bytes=uploaded_file.getvalue()
        result=extract_pdf_pages(pdf_bytes,uploaded_file.name)
        if result["status"]=="success":
            st.success("PDF Extraction successful!!")
            st.write(f"**Document:**{result['source']}")
            st.write(f"**Total Pages:**{result['total_pages']}")
            st.write(f"**Document ID:**{result['document_id']}")

            if result["empty_pages"]:
                st.warning("No text is extracted from pages: "
                f"{result["empty_pages"]}."
                "These may be blank or scanned pages.")

            for page in result["pages"]:
                with st.expander(
                    f"Page{page["page_number"]}"
                    f"({page['char_count']} characters)"
                ):
                    if page["text"]:
                        st.text_area(
                            "Extracted Text",
                            value=page["text"],
                            height=250,
                            key=f"page_{page["page_number"]}"
                        )
                    else:
                        st.warning("No text extracted from this page.")
        else:
            st.error(result["message"])

# QUERY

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