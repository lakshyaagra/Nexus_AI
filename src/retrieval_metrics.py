from pathlib import Path

def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")
    
    top_k = retrieved_ids[:k]

    relevant_count = sum(
        1 for chunk_id in top_k
        if chunk_id in relevant_ids
    )
    return relevant_count / k

def recall_at_k(retrieved_ids, relevant_ids, k):

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]

    relevant_count = sum(
        1 for chunk_id in top_k
        if chunk_id in relevant_ids
    )
    return relevant_count / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1 / rank
    return 0.0


def mean_reciprocal_rank(results):

    if not results:
        return 0.0

    total_rr = sum(
        reciprocal_rank(retrieved_ids, relevant_ids)
        for retrieved_ids, relevant_ids in results
    )
    return total_rr / len(results)

def get_relevant_chunk_ids(record, all_chunks):
    expected_sources = {
        Path(source).name
        for source in record["expected_sources"]
    }
    expected_pages = set(record["expected_pages"])
    relevant_ids = set()

    for chunk in all_chunks:
        source = Path(chunk["source"]).name
        chunk_pages = set(
            chunk.get("page_numbers", [])
        )
        if (
            source in expected_sources
            and chunk_pages.intersection(expected_pages)
        ):
            relevant_ids.add(chunk["id"])

    return relevant_ids
