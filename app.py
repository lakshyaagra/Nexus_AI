import os
import streamlit as st

from src.rag_pipeline import ask_nexus, build_advanced_pipeline
from src.pdf_loader import extract_pdf_pages
from src.chunker import chunk_pages
from src.embedder import embed_chunks
from src.vector_store import NexusVectorStore
from src.retriever import NexusRetriever
from src.bm25_retriever import BM25Retriever
from src.hybrid_retriever import HybridRetriever
from src.multi_query_retreiver import MultiQueryRetriever
from src.reranker import CrossEncoderReranker
from src.mmr_selector import MMRSelector
from google import genai
from src.context_packer import ContextPacker
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL")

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

uploaded_files=st.file_uploader(
    "Upload Pdf Files",type=["pdf"],accept_multiple_files=True
)

if uploaded_files:
    selected_name = st.selectbox(
        "Select a PDF to process",
        options=[f.name for f in uploaded_files]
    )
    uploaded_file = next(f for f in uploaded_files if f.name == selected_name)
    if uploaded_file.size >20*1024*1024:
        st.error("File is too large. Maximum 20 MB is allowed.")
    else:
        pdf_bytes=uploaded_file.getvalue()
        result=extract_pdf_pages(pdf_bytes,uploaded_file.name)
        if result["status"]=="success":
            st.success("PDF Extraction successful!!")
            # -------------------------
            # DOCUMENT SUMMARY
            # -------------------------

            st.subheader("Document Summary")
            col1,col2,col3,col4=st.columns(4)

            col1.metric("Total Pages",result["total_pages"])
            col2.metric("Total Characters",result["total_chars"])
            col3.metric("Total Words",result["total_words"])
            col4.metric("File Size",f"{result['file_size_bytes'] / 1024:.1f} KB")

            st.write(f"**Source:**{result['source']}")
            st.write(f"**Document ID:**{result['document_id']}")
            st.write(f"**Total Pages:**{result['total_pages']}")

            # -------------------------
            # QUALITY WARNINGS
            # -------------------------

            st.subheader("Extraction Quality")

            if result["empty_pages"]:
                st.warning("Empty pages: " f"{result['empty_pages']}")

            if result["low_text_pages"]:
                st.warning("Low-text pages: " f"{result['low_text_pages']}")

            if not result["warnings"]:
                st.success("No extraction warnings detected.") 

            else:
                for warning in result["warnings"]:
                    st.warning(warning)

            # -------------------------
            # PAGE PREVIEW
            # -------------------------

            st.subheader("Page-wise Text Preview")

            for page in result["pages"]:
                with st.expander(
                    f"Page{page['page_number']} "
                    f"| {page['word_count']} words "
                    f"| {page['char_count']} characters"
                ):
                    if page["text"]:
                        st.text_area(
                            "Extracted Text",
                            value=page["text"],
                            height=250,
                            key=f"{result['document_id']}_page_{page['page_number']}"
                        )
                    else:
                        st.warning("No text extracted from this page.")

            # -------------------------
            # CHUNKING SECTION
            # -------------------------
            st.divider()
            st.header("Document Chunking")
            chunk_size = st.number_input("Chunk size (words)",min_value=10,max_value=2000,value=200,step=10)
            overlap = st.number_input("Chunk overlap (words)",min_value=0,max_value=int(chunk_size)-1,
                                                                value=min(40,int(chunk_size)-1),step=5)

            if st.button("Generate Chunks"):
                chunks = chunk_pages(result["pages"], chunk_size=int(chunk_size), overlap=int(overlap))

                st.session_state["nexus_chunks"] = chunks
                st.session_state["nexus_chunk_document"] = (result["document_id"])
                st.session_state.pop("nexus_embedded_chunks", None)

            # DISPLAY GENERATED CHUNKS
            chunks=st.session_state.get("nexus_chunks",[])
            current_document=st.session_state.get("nexus_chunk_document")

            if (chunks and current_document == result["document_id"]):
                st.success(f"Generated {len(chunks)} chunks successfully.")

                st.metric("Total Chunks",len(chunks))

                for chunk in chunks:
                    with st.expander(
                        f"Chunk {chunk['chunk_index']} | "
                        f"{chunk['word_count']} words | "
                        f"Pages {chunk['page_numbers']}"
                    ):
                        st.write(f"**Chunk ID:** {chunk['chunk_id']}")
                        st.write(f"**Source:** {chunk['source']}")
                        st.write(
                            f"**Word range:** "
                            f"{chunk['start_word']} – "
                            f"{chunk['end_word']}"
                        )
                        st.write("**Chunk text:**")
                        st.write(chunk["text"])

            # ------------------
            # EMBEDDINGS SECTION
            # ------------------

            st.divider()

            store = NexusVectorStore()
            st.subheader("Nexus Vector Database")
            st.metric("Stored chunks", store.count())

            if st.button("Clear Nexus Database"):
                store.clear()
                st.session_state.pop("nexus_chunks", None)
                st.session_state.pop("nexus_embedded_chunks", None)
                st.success("Nexus Vector Database cleared!")
                st.rerun()

            st.subheader("Generate Embeddings")
            current_chunks = st.session_state.get("nexus_chunks", [])

            if current_chunks and current_document == result["document_id"]:
                if st.button("Generate Chunk Embeddings"):
                    with st.spinner("Generating embeddings..."):
                        embedded_chunks = embed_chunks(current_chunks)
                        st.session_state["nexus_embedded_chunks"] = embedded_chunks


                    st.success(f"Generated {len(embedded_chunks)} embeddings!")

                embedded_chunks = st.session_state.get("nexus_embedded_chunks", [])

                if embedded_chunks:
                    st.write("Embedded chunks:", len(embedded_chunks))
                    st.write("Embedding dimension:", embedded_chunks[0]["embedding_dimension"])
                    st.write("Embedding model:", embedded_chunks[0]["embedding_model"])

                    if st.button("Save Embeddings to Nexus Database"):
                        try:
                            processed = store.upsert_chunks(embedded_chunks)
                            st.success(f"Successfully processed {processed} chunks!")
                            st.rerun()
                        except Exception as error:
                            st.error(f"Database error: {error}")

                    selected_idx = st.selectbox(
                        "Select chunk to inspect embedding",
                        options=range(len(embedded_chunks)),
                        format_func=lambda i: (
                            f"Chunk {embedded_chunks[i]['chunk_index']} "
                            f"({embedded_chunks[i]['word_count']} words)"
                        ),
                    )
                    show_full = st.checkbox("Show all 384 values", value=False)

                    chosen_embedding = embedded_chunks[selected_idx]["embedding"]
                    with st.expander("View embedding vector", expanded=True):
                        st.write(chosen_embedding if show_full else chosen_embedding[:10])
            else:
                st.info("Generate document chunks before generating embeddings.")
        else:
            st.error(result["message"])

# UNIFIED QUERY & RAG GENERATION

st.divider()
st.header("Ask Nexus")

question = st.text_input(
    "Ask a question about your uploaded documents",
    placeholder="e.g. What projects and technologies are listed in this document?",
    key="nexus_question"
)

with st.expander("Retrieval Settings (Optional)"):
    top_k = st.slider("Number of chunks (Top-K)", min_value=1, max_value=10, value=3)
    source_filter = st.text_input("Filter by PDF filename", placeholder="e.g. resume.pdf")
    similarity_threshold = st.number_input(
        "Minimum similarity (-1.0 = no filter)",
        min_value=-1.0, max_value=1.0, value=-1.0, step=0.05
    )

col1, col2 = st.columns(2)
generate_clicked = col1.button("Generate Answer (RAG)", type="primary")
search_only_clicked = col2.button("Search Chunks Only (Debug)")

if generate_clicked or search_only_clicked:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        retriever = NexusRetriever()
        min_sim = None if similarity_threshold == -1.0 else similarity_threshold
        src = source_filter.strip() or None

        if generate_clicked:
            with st.spinner("Nexus is thinking..."):
                try:
                    result = ask_nexus(
                        question=question,
                        retriever=retriever,
                        top_k=top_k,
                        source=src,
                        min_similarity=min_sim,
                    )

                    status = result.get("status")

                    if status == "answered":
                        st.success("Answer generated")
                        st.markdown(result["answer"])
                    elif status == "partial":
                        st.warning("Partially supported answer")
                        st.markdown(result["answer"])
                    elif status == "abstained":
                        st.info("Insufficient document evidence")
                        st.markdown(result["answer"])
                    else:
                        st.error("Citation verification failed")
                        st.markdown(result["answer"])

                    if result.get("sources"):
                        st.subheader("Sources")

                        for source in result["sources"]:
                            pages = source["page_numbers"]
                            page_text = (
                                ", ".join(map(str, pages))
                                if pages
                                else "Page information unavailable"
                            )

                            st.markdown(
                                f"**[{source['citation_id']}]** "
                                f"{source['source']} — Pages: {page_text}"
                            )

                    if result.get("retrieved_chunks"):
                        with st.expander("Retrieved Context"):
                            for index, chunk in enumerate(
                                result["retrieved_chunks"], start=1
                            ):
                                st.write(f"Retrieved Chunk {index}")
                                st.write(chunk.get("text", chunk.get("document", "")))

                except Exception as e:
                    st.error(f"Something went wrong: {e}")

        elif search_only_clicked:
            with st.spinner("Searching relevant chunks..."):
                try:
                    results = retriever.retrieve(
                        query=question,
                        top_k=top_k,
                        source=src,
                        min_similarity=min_sim
                    )
                    if not results:
                        st.info("No relevant chunks found.")
                    else:
                        st.success(f"Retrieved {len(results)} relevant chunks.")
                        for rank, item in enumerate(results, start=1):
                            meta = item["metadata"]
                            with st.expander(f"Result {rank} | Similarity: {item['similarity']:.4f}"):
                                st.write(item["text"])
                                st.caption(f"Source: {meta['source']} | Pages: {meta['page_numbers']}")
                except Exception as error:
                    st.error(f"Retrieval failed: {error}")


st.divider()
st.header("BM25 Keyword Search")

if st.button("Build / Refresh BM25 Index"):

    try:
        store= NexusVectorStore()
        all_chunks = store.get_all_chunks()

        if not all_chunks:
            st.warning("No chunks found. Upload and store documents first.")

        else:
            st.session_state.bm25_retriever = BM25Retriever(all_chunks)

            st.success(
                f"BM25 index built with {len(all_chunks)} chunks."
            )

    except ValueError as error:
        st.error(str(error))

# -------------------------
#  BM25 SEARCH
# -------------------------
if "bm25_retriever" in st.session_state:

    bm25_query = st.text_input(
        "Enter a keyword-based search query",
        key="bm25_query"
    )

    bm25_top_k = st.slider("BM25 Top-K",min_value=1,max_value=10,value=3,key="bm25_top_k")

    if st.button("Search with BM25"):
        try:
            results = st.session_state.bm25_retriever.retrieve(
                bm25_query,
                top_k=bm25_top_k
            )

            if not results:
                st.info("No matching chunks found.")

            for result in results:
                with st.expander(
                    f"Rank {result['rank']} | "
                    f"Score: {result['bm25_score']:.4f}"
                ):
                    st.write(result["text"])
                    st.caption(
                        f"Source: {result.get('source', 'Unknown')}"
                    )
                    st.caption(
                        f"Pages: {result.get('page_numbers', [])}"
                    )

        except ValueError as error:
            st.error(str(error))

# -------------------------
# HYBRID SEARCH (DENSE + BM25)
# -------------------------
st.divider()
st.header("Hybrid Search (Dense + BM25)")

if st.button("Build / Refresh Hybrid Search"):
    if "bm25_retriever" not in st.session_state:
        st.warning("Build the BM25 index first.")
    else:
        st.session_state.hybrid_retriever = HybridRetriever(
            dense_retriever=NexusRetriever(),
            bm25_retriever=st.session_state.bm25_retriever,
            rank_constant=60,
        )
        st.success("Hybrid search is ready!")

if "hybrid_retriever" in st.session_state:
    hybrid_query = st.text_input(
        "Ask your knowledge base",
        key="hybrid_query",
    )

    hybrid_top_k = st.slider(
        "Hybrid Top-K",
        min_value=1,
        max_value=10,
        value=5,
        key="hybrid_top_k",
    )

    if st.button("Search with Hybrid Retrieval"):
        try:
            results = st.session_state.hybrid_retriever.retrieve(
                query=hybrid_query,
                top_k=hybrid_top_k,
                dense_top_k=10,
                bm25_top_k=10,
            )

            if not results:
                st.info("No relevant chunks found.")

            for result in results:
                dense_rank = result.get("dense_rank")
                bm25_rank = result.get("bm25_rank")

                with st.expander(
                    f"Rank {result.get('rank', '-')} "
                    f"| RRF: {result['rrf_score']:.5f} "
                    f"| Dense: #{dense_rank if dense_rank is not None else '-'} "
                    f"| BM25: #{bm25_rank if bm25_rank is not None else '-'}"
                ):
                    st.write(result["text"])
                    st.caption(
                        f"Source: {result.get('source', 'Unknown')} "
                        f"| Pages: {result.get('page_numbers', [])}"
                    )

        except ValueError as error:
            st.error(str(error))

if st.button("Build Multi-Query Search"):

    if "hybrid_retriever" not in st.session_state:
        st.warning("Build Hybrid Search first.")

    else:

        try:
            st.session_state.multi_query_retriever = (
                MultiQueryRetriever(
                    hybrid_retriever=st.session_state.hybrid_retriever,
                    rank_constant=60
                )
            )

            st.success("Multi-Query Search is ready!")

        except Exception as error:
            st.error(f"Could not initialize Multi-Query: {error}")

st.divider()
st.header("Multi-Query Retrieval")

if "multi_query_retriever" in st.session_state:

    multi_query_question = st.text_input(
        "Ask your question",
        key="multi_query_question"
    )

    multi_query_top_k = st.slider(
        "Multi-Query Top-K",
        min_value=1,
        max_value=10,
        value=5,
        key="multi_query_top_k"
    )

    if st.button("Search with Multi-Query"):

        try:
            output = st.session_state.multi_query_retriever.retrieve(
                question=multi_query_question,
                top_k=multi_query_top_k,
                per_query_top_k=10
            )

            st.subheader("Generated Queries")

            st.write("**Original:**", output["original_query"])
            st.write("**Rewritten:**", output["rewritten_query"])

            for index, query in enumerate(
                output["alternative_queries"],
                start=1
            ):
                st.write(f"**Alternative {index}:** {query}")

            st.write(
                "**Total searches:**",
                len(output["search_queries"])
            )

            st.subheader("Retrieved Results")

            if not output["results"]:
                st.info("No matching chunks found.")

            for result in output["results"]:

                with st.expander(
                    f"Rank {result['rank']} | "
                    f"RRF: {result['rrf_score']:.5f}"
                ):

                    st.write(result["text"])

                    st.caption(
                        f"Source: {result.get('source', 'Unknown')}"
                    )

                    st.caption(
                        f"Pages: {result.get('page_numbers', [])}"
                    )

                    st.caption("Matched queries:")

                    for query in result["matched_queries"]:
                        st.write(f"- {query}")

        except Exception as error:
            st.error(f"Multi-Query retrieval failed: {error}")

else:
    st.info("Build Hybrid Search and then Multi-Query Search first.")

# -------------------------
# CROSS-ENCODER RERANKING
# -------------------------
st.divider()
st.header("Cross-Encoder Reranking")

if "reranker" not in st.session_state:
    with st.spinner("Loading Cross-Encoder reranker model..."):
        st.session_state.reranker = CrossEncoderReranker()

if "multi_query_retriever" not in st.session_state:
    st.info("Build Hybrid Search and Multi-Query Search first.")
else:
    rerank_question = st.text_input(
        "Enter a question for reranking",
        key="rerank_question"
    )

    if st.button("Run Reranking") and rerank_question.strip():
        try:
            with st.spinner("Retrieving candidates and reranking..."):
                retrieval_output = st.session_state.multi_query_retriever.retrieve(
                    rerank_question,
                    top_k=20
                )

                candidates = retrieval_output["results"]

                final_results = st.session_state.reranker.rerank(
                    query=rerank_question,
                    chunks=candidates,
                    top_k=5
                )

            st.subheader("Reranked Results")

            if not final_results:
                st.info("No matching chunks found.")

            for i, chunk in enumerate(final_results, start=1):
                with st.expander(
                    f"Rank {i} | Rerank Score: {chunk['rerank_score']:.4f}"
                ):
                    st.write(chunk.get("text", ""))
                    st.caption(
                        f"Source: {chunk.get('source', 'Unknown')} "
                        f"| Pages: {chunk.get('page_numbers', [])}"
                    )

        except Exception as error:
            st.error(f"Reranking failed: {error}")

# -------------------------
# MMR — DIVERSE CONTEXT SELECTION
# -------------------------
st.divider()
st.header("MMR — Diverse Context Selection")

if "mmr_selector" not in st.session_state:
    # Reuse the Cross-Encoder's SentenceTransformer model only if it exposes one;
    # otherwise MMRSelector loads all-MiniLM-L6-v2 once into session_state.
    st.session_state.mmr_selector = MMRSelector()

if "multi_query_retriever" not in st.session_state or "reranker" not in st.session_state:
    st.info("Build Hybrid Search and Multi-Query Search first.")
else:
    mmr_question = st.text_input(
        "Enter a question for MMR",
        key="mmr_question",
    )

    lambda_value = st.slider(
        "Relevance vs Diversity",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        key="mmr_lambda",
    )

    if st.button("Run MMR") and mmr_question.strip():
        try:
            with st.spinner("Retrieving, reranking, and selecting diverse chunks..."):
                retrieval_output = st.session_state.multi_query_retriever.retrieve(
                    mmr_question,
                    top_k=20,
                )
                candidates = retrieval_output["results"]

                reranked_chunks = st.session_state.reranker.rerank(
                    query=mmr_question,
                    chunks=candidates,
                    top_k=20,
                )

                final_chunks = st.session_state.mmr_selector.select(
                    query=mmr_question,
                    chunks=reranked_chunks,
                    top_k=5,
                    lambda_mult=lambda_value,
                )

            st.subheader("Selected Context")

            if not final_chunks:
                st.info("No diverse chunks selected.")

            for chunk in final_chunks:
                with st.expander(
                    f"MMR Rank {chunk['mmr_rank']} | "
                    f"MMR: {chunk['mmr_score']:.4f} | "
                    f"Rerank: {chunk.get('rerank_score', 0.0):.4f}"
                ):
                    st.write(chunk.get("text", ""))
                    st.caption(
                        f"Source: {chunk.get('source', 'Unknown')} "
                        f"| Pages: {chunk.get('page_numbers', [])}"
                    )

        except Exception as error:
            st.error(f"MMR selection failed: {error}")


# -------------------------
# TOKEN-AWARE CONTEXT PACKING
# -------------------------
st.divider()
st.header("Token-Aware Context Packing")

if "context_packer" not in st.session_state:
    if not api_key or not model:
        st.error("GEMINI_API_KEY or GEMINI_MODEL is missing in your .env file.")
    else:
        client = genai.Client(api_key=api_key)

        def count_gemini_tokens(text):
            if not text:
                return 0
            response = client.models.count_tokens(
                model=model,
                contents=text
            )
            return response.total_tokens

        st.session_state.context_packer = ContextPacker(
            token_counter=count_gemini_tokens
        )

if (
    "multi_query_retriever" not in st.session_state
    or "reranker" not in st.session_state
    or "mmr_selector" not in st.session_state
    or "context_packer" not in st.session_state
):
    st.info("Build Hybrid Search and Multi-Query Search first (and ensure GEMINI_API_KEY/GEMINI_MODEL are set).")
else:
    pack_question = st.text_input(
        "Enter your question for context packing",
        key="pack_question",
    )

    token_budget = st.slider(
        "Maximum context tokens",
        min_value=500,
        max_value=5000,
        value=3000,
        step=100
    )
    
    if st.button("Pack Context") and pack_question.strip():
        try:
            with st.spinner("Retrieving, reranking, selecting, and packing context..."):
                retrieval_output = st.session_state.multi_query_retriever.retrieve(
                    pack_question,
                    top_k=20,
                )
                candidates = retrieval_output["results"]

                reranked_chunks = st.session_state.reranker.rerank(
                    query=pack_question,
                    chunks=candidates,
                    top_k=20,
                )

                mmr_chunks = st.session_state.mmr_selector.select(
                    query=pack_question,
                    chunks=reranked_chunks,
                    top_k=10,
                    lambda_mult=0.5,
                )

                packed = st.session_state.context_packer.pack(
                    chunks=mmr_chunks,
                    max_tokens=token_budget,
                )

            col1, col2, col3 = st.columns(3)
            col1.metric("Used Tokens", f"{packed['used_tokens']} / {packed['max_tokens']}")
            col2.metric("Included Chunks", len(packed["chunks"]))
            col3.metric("Skipped Chunks", len(packed["skipped_chunks"]))

            if packed["context"]:
                st.subheader("Final Packed Context")
                st.text_area(
                    "Context sent to LLM",
                    value=packed["context"],
                    height=350,
                    key="packed_context_output",
                )
            else:
                st.warning("No chunks fit within the selected token budget.")

        except Exception as error:
            st.error(f"Context packing failed: {error}")

# -------------------------
# ADVANCED RAG PIPELINE (DAY 20)
# -------------------------
st.divider()
st.header("Advanced RAG Pipeline (Multi-Query -> Rerank -> MMR -> Pack)")

if (
    "multi_query_retriever" not in st.session_state
    or "reranker" not in st.session_state
    or "mmr_selector" not in st.session_state
    or "context_packer" not in st.session_state
):
    st.info(
        "Build Hybrid Search and Multi-Query Search first (and ensure "
        "GEMINI_API_KEY/GEMINI_MODEL are set) to run Advanced RAG."
    )
else:
    adv_question = st.text_input(
        "Ask a question using Advanced RAG",
        key="adv_rag_question",
    )

    col_a, col_b, col_c = st.columns(3)
    adv_budget = col_a.number_input(
        "Context token budget",
        min_value=500,
        max_value=8000,
        value=2000,
        step=250,
        key="adv_budget",
    )
    adv_rerank_k = col_b.number_input(
        "Rerank top-K",
        min_value=1,
        max_value=20,
        value=10,
        key="adv_rerank_k",
    )
    adv_final_k = col_c.number_input(
        "MMR final top-K",
        min_value=1,
        max_value=10,
        value=5,
        key="adv_final_k",
    )

    if st.button("Run Advanced RAG", type="primary") and adv_question.strip():
        try:
            with st.spinner("Running Advanced RAG pipeline..."):
                advanced_pipeline = build_advanced_pipeline(
                    multi_query_retriever=st.session_state.multi_query_retriever,
                    reranker=st.session_state.reranker,
                    mmr_selector=st.session_state.mmr_selector,
                    context_packer=st.session_state.context_packer,
                )

                adv_result = ask_nexus(
                    question=adv_question,
                    retriever=NexusRetriever(),
                    use_advanced_rag=True,
                    advanced_pipeline=advanced_pipeline,
                )

            status = adv_result.get("status")
            if status == "answered":
                st.success("Answer generated")
            elif status == "partial":
                st.warning("Partially supported answer")
            elif status == "abstained":
                st.info("Insufficient document evidence")
            elif status == "citation_error":
                st.error("Citation verification failed")
            else:
                st.error(f"Pipeline status: {status}")

            st.markdown(adv_result.get("answer", ""))

            if adv_result.get("citations"):
                st.subheader("Sources")
                for src_item in adv_result["citations"]:
                    pages = src_item.get("page_numbers", [])
                    page_text = ", ".join(map(str, pages)) if pages else "N/A"
                    st.markdown(
                        f"**[{src_item.get('citation_id')}]** "
                        f"{src_item.get('source', 'Unknown')} — Pages: {page_text}"
                    )

            with st.expander("Pipeline Diagnostics & Timings"):
                st.json({
                    "retrieved_count": adv_result.get("retrieved_count"),
                    "reranked_count": adv_result.get("reranked_count"),
                    "selected_count": adv_result.get("selected_count"),
                    "packed_count": adv_result.get("packed_count"),
                    "timings": adv_result.get("timings", {}),
                })

        except Exception as error:
            st.error(f"Advanced RAG failed: {error}")