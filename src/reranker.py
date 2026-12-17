from sentence_transformers import CrossEncoder

class CrossEncoderReranker:

    def __init__(self,model_name="cross-encoder/ms-marco-MiniLM-L6-v2",device=None):

        self.model = CrossEncoder(model_name,device=device)

    def rerank(self,query,chunks,top_k=5):
        """
        Reorders retrieved chunks using Cross-Encoder
        relevance scores.

        query: original user question
        chunks: candidate chunks from MultiQueryRetriever
        top_k: number of final chunks to return
        """

        if not chunks:
            return []

        # Extract chunk text from the existing result format.
        pairs = []

        for chunk in chunks:
            chunk_text = chunk.get("text")

            if chunk_text is None:
                chunk_text = chunk.get("page_content", "")

            pairs.append((query, chunk_text))

        # Calculate relevance scores for all query-chunk pairs.
        scores = self.model.predict(pairs,batch_size=16,show_progress_bar=False)

        # Attach reranking scores without losing existing metadata.
        reranked_chunks = []

        for chunk, score in zip(chunks, scores):
            updated_chunk = chunk.copy()
            updated_chunk["rerank_score"] = float(score)
            reranked_chunks.append(updated_chunk)

        # Highest relevance score comes first.
        reranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked_chunks[:top_k]
