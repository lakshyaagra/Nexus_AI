import os
from src.generator import generate_answer
from src.citations import (prepare_citation_context,validate_citations,get_cited_sources)
from src.grounding import (should_abstain_from_retrieval,classify_response)
from src.advanced_rag_pipeline import AdvancedRAGPipeline

MIN_SIMILARITY = float(
    os.getenv("NEXUS_MIN_SIMILARITY", "0.20")
)

def ask_nexus(question, retriever, top_k=3, source=None, min_similarity=None,use_advanced_rag=False,advanced_pipeline=None,):
    if use_advanced_rag:
        if advanced_pipeline is None:
            raise ValueError("advanced_pipeline must be provided when use_advanced_rag=True")
        return advanced_pipeline.run(question)
    retrieved_chunks = retriever.retrieve(
        query=question,
        top_k=top_k,
        source=source,
        min_similarity=min_similarity,
        
    )

    # Case 1: No relevant evidence.
    if should_abstain_from_retrieval(retrieved_chunks,min_similarity=MIN_SIMILARITY):
        return {
            "answer": (
                "The uploaded documents do not contain "
                "enough relevant information to answer "
                "this question."
            ),
            "status": "abstained",
            "retrieved_chunks": retrieved_chunks,
            "sources": [],
            "citation_validation": None
        }

    context, sources = prepare_citation_context(
        retrieved_chunks
    )
    if not context or not sources:
        return {
            "answer": "Retrieved content does not contain usable source information.",
            "retrieved_chunks": retrieved_chunks,
            "sources": [],
            "citation_validation": {
                "valid": True,
                "cited_ids": [],
                "invalid_ids": []
            }
        }

    # Generate grounded response.
    raw_answer = generate_answer(question=question,context=context)
    
    # Identify answered, partial or abstained response.
    classified = classify_response(raw_answer)

    status = classified["status"]
    answer = classified["answer"]

    # If Gemini abstains, no citation is required.
    if status == "abstained":
        return {
            "answer": answer,
            "status": "abstained",
            "retrieved_chunks": retrieved_chunks,
            "sources": [],
            "citation_validation": None
        }

    # Validate citations for full and partial answers.
    validation = validate_citations(
        answer=answer,
        sources=sources
    )

    # Fail closed if references are invalid or missing.
    if (
        not validation["valid"]
        or not validation["cited_ids"]
    ):
        return {
            "answer": (
                "Nexus could not verify the references "
                "in its generated answer. Please retry."
            ),
            "status": "citation_error",
            "retrieved_chunks": retrieved_chunks,
            "sources": [],
            "citation_validation": validation
        }

    cited_sources = get_cited_sources(
        answer=answer,
        sources=sources
    )

    return {
        "answer": answer,
        "status": status,
        "retrieved_chunks": retrieved_chunks,
        "sources": cited_sources,
        "citation_validation": validation
    }

def build_advanced_pipeline(multi_query_retriever,reranker,mmr_selector,context_packer,):
    multi_query_fn = lambda question, top_k: (
        multi_query_retriever.retrieve(
            question,
            top_k=top_k
        )
    )
    reranker_fn = lambda question, chunks, top_k: (
        reranker.rerank(
            question,
            chunks,
            top_k=top_k
        )
    )

    mmr_fn = lambda question, chunks, top_k: (
        mmr_selector.select(
            question,
            chunks,
            top_k=top_k
        )
    )

    def packer_fn(chunks, budget):
        packed = context_packer.pack(chunks, max_tokens=budget)
        # Re-format packed chunks with prepare_citation_context so citation IDs
        # match validate_citations exactly.
        context, sources = prepare_citation_context(packed["chunks"])
        return {
            "context": context,
            "sources": sources,
            "chunks": packed["chunks"],
            "used_tokens": packed["used_tokens"],
            "max_tokens": packed["max_tokens"],
        }

    generator_fn = lambda question, context: (
        generate_answer(question=question, context=context)
    )

    def retrieval_gate_fn(question, candidates):
        abstain = should_abstain_from_retrieval(
            candidates,
            min_similarity=MIN_SIMILARITY
        )
        return {
            "allowed": not abstain,
            "reason": "Insufficient retrieval evidence." if abstain else None,
        }

    def citation_fn(answer, sources):
        classified = classify_response(answer)
        if classified["status"] == "abstained":
            return {"valid": True, "citations": []}

        validation = validate_citations(
            answer=classified["answer"],
            sources=sources
        )
        valid = bool(validation["valid"] and validation["cited_ids"])
        citations = (
            get_cited_sources(answer=classified["answer"], sources=sources)
            if valid
            else []
        )
        return {"valid": valid, "citations": citations}

    def grounding_fn(question, answer, selected_chunks):
        classified = classify_response(answer)
        return {"status": classified["status"]}

    return AdvancedRAGPipeline(
        multi_query_retriever=multi_query_fn,
        reranker=reranker_fn,
        mmr_selector=mmr_fn,
        context_packer=packer_fn,
        generator=generator_fn,
        citation_validator=citation_fn,
        retrieval_gate=retrieval_gate_fn,
        answer_grounding=grounding_fn,
    )