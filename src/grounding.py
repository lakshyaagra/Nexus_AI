import math

def get_similarity(chunk):

    similarity = chunk.get("similarity")

    if similarity is None:
        metadata = chunk.get("metadata") or {}
        similarity = metadata.get("similarity")

    if similarity is None:
        return None

    try:
        similarity = float(similarity)
    except (ValueError, TypeError):
        return None

    if not math.isfinite(similarity):
        return None

    return similarity


def should_abstain_from_retrieval(retrieved_chunks,min_similarity=0.35):

    if not retrieved_chunks:
        return True

    scores = [
        get_similarity(chunk)
        for chunk in retrieved_chunks
    ]

    # If scores are unavailable, don't assume
    # that the retrieved evidence is irrelevant.
    available_scores = [
        score for score in scores
        if score is not None
    ]

    if not available_scores:
        return False

    best_similarity = max(available_scores)
    return best_similarity < min_similarity


def classify_response(answer):

    answer=answer.strip()

    if answer.startswith("ABSTAIN:"):
        return {
            "status": "abstained",
            "answer": answer[len("ABSTAIN:"):].strip()
        }
    if answer.startswith("PARTIAL:"):
        return {
            "status": "partial",
            "answer": answer[len("PARTIAL:"):].strip()
        }
    
    return {
        "status": "answered",
        "answer": answer
    }