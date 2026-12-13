from src.generator import generate_answer
from src.citations import (
    prepare_citation_context,
    validate_citations,
    get_cited_sources
)

def ask_nexus(question, retriever, top_k=3, source=None, min_similarity=None):
    retrieved_chunks = retriever.retrieve(
        query=question,
        top_k=top_k,
        source=source,
        min_similarity=min_similarity,
    )

    if not retrieved_chunks:
        return {
            "answer": "No relevant information was found.",
            "retrieved_chunks": [],
            "sources": [],
            "citation_validation": {
                "valid": True,
                "cited_ids": [],
                "invalid_ids": []
            }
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
    answer = generate_answer(question=question,context=context)

    validation = validate_citations(answer=answer,sources=sources)

    if not validation["valid"]:
        return {
            "answer": "Nexus generated invalid citation references. Please retry.",
            "retrieved_chunks": retrieved_chunks,
            "sources": [],
            "citation_validation": validation
        }

    cited_sources = get_cited_sources(answer=answer,sources=sources)

    return {
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "sources": cited_sources,
        "citation_validation": validation
    }