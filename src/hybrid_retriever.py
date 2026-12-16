
class HybridRetriever:

    def __init__(
        self,
        dense_retriever,
        bm25_retriever,
        rank_constant=60
    ):
        if rank_constant < 1:
            raise ValueError("rank_constant must be >= 1")

        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rank_constant = rank_constant

    @staticmethod
    def _get_chunk_id(chunk):
        """
        Get a stable identity for matching the same chunk
        across dense and BM25 results.
        """

        chunk_id = chunk.get("id") or chunk.get("chunk_id")

        if chunk_id is not None:
            return str(chunk_id)

        # Fallback if a retriever does not return a chunk ID
        pages = chunk.get("page_numbers", [])

        return (
            chunk.get("document_id"),
            chunk.get("source"),
            chunk.get("chunk_index"),
            tuple(pages) if isinstance(pages, list) else pages,
            chunk.get("text", "")
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        dense_top_k: int = 10,
        bm25_top_k: int = 10
    ) -> list[dict]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0 or dense_top_k <= 0 or bm25_top_k <= 0:
            raise ValueError("All top_k values must be greater than zero")

        # 1. Run both retrievers independently
        dense_results = self.dense_retriever.retrieve(
            query,
            top_k=dense_top_k
        )

        bm25_results = self.bm25_retriever.retrieve(
            query,
            top_k=bm25_top_k
        )

        # 2. Store the combined results by chunk identity
        fused_results = {}

        # 3. Add dense retrieval contributions
        for rank, chunk in enumerate(dense_results, start=1):

            chunk_id = self._get_chunk_id(chunk)

            if chunk_id not in fused_results:
                fused_results[chunk_id] = chunk.copy()
                fused_results[chunk_id]["rrf_score"] = 0.0
                fused_results[chunk_id]["retrieval_sources"] = []
                fused_results[chunk_id]["dense_rank"] = None
                fused_results[chunk_id]["bm25_rank"] = None

            fused_results[chunk_id]["rrf_score"] += (
                1.0 / (self.rank_constant + rank)
            )

            fused_results[chunk_id]["dense_rank"] = rank
            fused_results[chunk_id]["retrieval_sources"].append("dense")

        # 4. Add BM25 retrieval contributions
        for rank, chunk in enumerate(bm25_results, start=1):

            chunk_id = self._get_chunk_id(chunk)

            if chunk_id not in fused_results:
                fused_results[chunk_id] = chunk.copy()
                fused_results[chunk_id]["rrf_score"] = 0.0
                fused_results[chunk_id]["retrieval_sources"] = []
                fused_results[chunk_id]["dense_rank"] = None
                fused_results[chunk_id]["bm25_rank"] = None

            fused_results[chunk_id]["rrf_score"] += (
                1.0 / (self.rank_constant + rank)
            )

            fused_results[chunk_id]["bm25_rank"] = rank
            fused_results[chunk_id]["retrieval_sources"].append("bm25")

        # 5. Sort by final RRF score
        ranked_results = sorted(
            fused_results.values(),
            key=lambda chunk: chunk["rrf_score"],
            reverse=True
        )

        for rank, chunk in enumerate(ranked_results, start=1):
           chunk["rank"] = rank

        # 6. Return final top-K results
        return ranked_results[:top_k]