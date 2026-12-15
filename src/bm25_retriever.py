import re
from rank_bm25 import BM25Okapi

def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase word tokens.
    Removes punctuation and extra symbols.
    """
    if not isinstance(text, str):
        return []

    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:

    def __init__(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("Cannot build BM25 index: no chunks found")

        self.chunks = chunks

        self.tokenized_corpus = [
            tokenize(chunk.get("text", ""))
            for chunk in chunks
        ]

        if not any(self.tokenized_corpus):
            raise ValueError("Cannot build BM25 index: all chunks are empty")

        # self.bm25 object is the BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        tokenized_query = tokenize(query)

        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        # Sort document indexes by descending BM25 score
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices:
            doc_tokens = self.tokenized_corpus[index]

            # Skip chunks that have zero keyword overlap with the query
            if not any(token in doc_tokens for token in tokenized_query):
                continue

            score = float(scores[index])

            result = self.chunks[index].copy()
            result["bm25_score"] = score
            result["rank"] = len(results) + 1

            results.append(result)

            if len(results) == top_k:
                break

        return results
