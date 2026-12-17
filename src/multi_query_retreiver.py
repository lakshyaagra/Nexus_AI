
from src.query_transformer import QueryTransformer


class MultiQueryRetriever:

    def __init__(
        self,
        hybrid_retriever,
        query_transformer=None,
        rank_constant=60
    ):

        if rank_constant < 1:
            raise ValueError("rank_constant must be >= 1")

        self.hybrid_retriever = hybrid_retriever

        self.query_transformer = (
            query_transformer or QueryTransformer()
        )

        self.rank_constant = rank_constant

    @staticmethod
    def _get_chunk_id(chunk):

        chunk_id = chunk.get("id") or chunk.get("chunk_id")

        if chunk_id is not None:
            return str(chunk_id)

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
        question: str,
        top_k: int = 5,
        per_query_top_k: int = 10
    ) -> dict:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty")

        if top_k <= 0 or per_query_top_k <= 0:
            raise ValueError("Top-K values must be greater than zero")

        original_query = question.strip()

        # 1. Generate rewritten and alternative queries
        try:
            transformed = self.query_transformer.generate_queries(
                original_query
            )

            rewritten_query = transformed["rewritten_query"]
            alternatives = transformed["alternative_queries"]

            if not isinstance(rewritten_query, str) or not rewritten_query.strip():
                raise ValueError("Invalid rewritten query")

            if not isinstance(alternatives, list):
                raise ValueError("Invalid alternative queries")

        except Exception as error:

            print(f"Query transformation failed: {error}")
            print("Falling back to original query.")

            rewritten_query = original_query
            alternatives = []

        # 2. Build a unique list of queries
        queries = [
            original_query,
            rewritten_query,
            *alternatives
        ]

        unique_queries = []
        seen_queries = set()

        for query in queries:

            if not isinstance(query, str) or not query.strip():
                continue

            normalized = query.strip().casefold()

            if normalized not in seen_queries:
                seen_queries.add(normalized)
                unique_queries.append(query.strip())

        # 3. Retrieve results for each query
        fused_results = {}

        for query in unique_queries:

            results = self.hybrid_retriever.retrieve(
                query=query,
                top_k=per_query_top_k
            )

            # 4. Fuse rankings across query variations
            for rank, chunk in enumerate(results, start=1):

                chunk_id = self._get_chunk_id(chunk)

                if chunk_id not in fused_results:

                    fused_results[chunk_id] = chunk.copy()

                    fused_results[chunk_id]["rrf_score"] = 0.0
                    fused_results[chunk_id]["matched_queries"] = []
                    fused_results[chunk_id]["query_ranks"] = []

                fused_results[chunk_id]["rrf_score"] += (
                    1.0 / (self.rank_constant + rank)
                )

                fused_results[chunk_id]["matched_queries"].append(query)

                fused_results[chunk_id]["query_ranks"].append({
                    "query": query,
                    "rank": rank
                })

        # 5. Sort by the combined score
        ranked_results = sorted(
            fused_results.values(),
            key=lambda chunk: chunk["rrf_score"],
            reverse=True
        )

        # 6. Assign final ranks
        for rank, chunk in enumerate(ranked_results, start=1):
            chunk["rank"] = rank

        return {
            "original_query": original_query,
            "rewritten_query": rewritten_query,
            "alternative_queries": alternatives,
            "search_queries": unique_queries,
            "results": ranked_results[:top_k]
        }
