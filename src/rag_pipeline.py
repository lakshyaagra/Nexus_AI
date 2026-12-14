import os
from src.generator import generate_answer
from src.citations import (
    prepare_citation_context,
    validate_citations,
    get_cited_sources
)
from src.grounding import (
    should_abstain_from_retrieval,
    classify_response
)

MIN_SIMILARITY = float(
    os.getenv("NEXUS_MIN_SIMILARITY", "0.20")
)

def ask_nexus(question, retriever, top_k=3, source=None, min_similarity=None):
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
