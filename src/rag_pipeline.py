from src.generator import generate_answer

def build_context(retrieved_chunks):

    context_parts = []
    for chunk in retrieved_chunks:
        text = chunk["text"]
        context_parts.append(text)

    return "\n\n".join(context_parts)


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
            "retrieved_chunks": []
        }

    context = build_context(retrieved_chunks)
    answer = generate_answer(question=question,context=context)

    return {
        "answer": answer,
        "retrieved_chunks": retrieved_chunks
    }