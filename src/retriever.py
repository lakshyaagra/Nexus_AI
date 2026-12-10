from src.embedder import embed_texts
from src.vector_store import NexusVectorStore

class NexusRetriever:

    def __init__(self, vector_store=None):
        self.vector_store = vector_store or NexusVectorStore()

    def retrieve(self,query:str,top_k:int=5,document_id:str | None=None,
                source: str | None = None,min_similarity: float | None = None)->list[dict]:
        """
        Convert a user query into an embedding
        and retrieve the most relevant chunks.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        if min_similarity is not None:
            if not isinstance(min_similarity, (int, float)):
                raise ValueError("Similarity threshold must be numeric")

            if not -1 <= min_similarity <= 1:
                raise ValueError("Similarity threshold must be between -1 and 1")

        # Step 1: Generate query embedding
        query_embedding = embed_texts([query])[0]

        # Step 2: Retrieve relevant chunks
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            document_id=document_id,
            source=source
        )

        # Step 3: Convert distance into similarity
        for result in results:
            distance = result["distance"]
            result["similarity"]=1.0-distance

        if min_similarity is not None:
            results = [
                result
                for result in results
                if result["similarity"] >= min_similarity
            ]
        
        return results
