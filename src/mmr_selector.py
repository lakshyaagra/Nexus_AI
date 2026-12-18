import numpy as np
from sentence_transformers import SentenceTransformer

class MMRSelector:
    def __init__(self,model_name="all-MiniLM-L6-v2",embedding_model=None):

        # Reuse an existing model if one is supplied.
        # Otherwise, load the Sentence Transformer model.
        self.model = embedding_model or SentenceTransformer(
            model_name
        )

    @staticmethod
    def _get_text(chunk):
        text = chunk.get("text")

        if text is None:
            text = chunk.get("page_content", "")

        return text

    def select(self,query,chunks,top_k=5,lambda_mult=0.5):

        if not 0 <= lambda_mult <= 1:
            raise ValueError("lambda_mult must be between 0 and 1")

        if not chunks or top_k <= 0:
            return []

        texts = [self._get_text(chunk) for chunk in chunks]

        if any(not text.strip() for text in texts):
            raise ValueError("Every chunk must contain non-empty text")

        # Embed the original query.
        query_embedding = self.model.encode([query],normalize_embeddings=True)[0]

        # Embed all candidate chunks.
        document_embeddings = self.model.encode(texts,normalize_embeddings=True)

        # Relevance of each chunk to the query.
        relevance_scores = document_embeddings @ query_embedding

        selected_indices = []
        remaining_indices = list(range(len(chunks)))

        while remaining_indices and len(selected_indices) < min( top_k, len(chunks) ):

            best_index = None
            best_score = float("-inf")

            for candidate_index in remaining_indices:

                relevance = relevance_scores[candidate_index]

                if not selected_indices:
                    redundancy = 0.0
                else:
                    similarities = (
                        document_embeddings[selected_indices]
                        @ document_embeddings[candidate_index]
                    )

                    redundancy = float(np.max(similarities))

                mmr_score = (
                    lambda_mult * float(relevance)
                    - (1 - lambda_mult) * redundancy
                )

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_index = candidate_index

            selected_indices.append(best_index)
            remaining_indices.remove(best_index)

        # Preserve all original chunk metadata.
        results = []

        for rank, index in enumerate(selected_indices, start=1):
            chunk = chunks[index].copy()

            chunk["mmr_score"] = float(
                lambda_mult * float(relevance_scores[index])
                - (1 - lambda_mult) * (
                    0.0 if rank == 1 else float(
                        np.max(
                            document_embeddings[selected_indices[:rank - 1]]
                            @ document_embeddings[index]
                        )
                    )
                )
            )

            chunk["mmr_rank"] = rank
            results.append(chunk)

        return results
