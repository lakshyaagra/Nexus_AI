from functools import lru_cache
import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load the embedding model once and reuse it.
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)

def embed_texts(texts: list[str], model=None) -> list[list[float]]:
    """
    Convert a list of texts into normalized embeddings.
    """
    if not texts:
        return []

    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError("All texts must be non-empty strings")

    if model is None:
        model = load_embedding_model()

    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError("Model must return a 2D embedding array")

    if vectors.shape[0] != len(texts):
        raise ValueError("Number of embeddings does not match input texts")

    return vectors.tolist()


def embed_chunks(chunks: list[dict],model=None)->list[dict]:
    """
    Add embeddings to chunk records while preserving metadata.
    """
    if not chunks:
        return []

    texts = [chunk.get("text", "") for chunk in chunks]
    embeddings = embed_texts(texts, model=model)
    embedded_chunks = []

    # zip(chunks,embeddings) Python ka ek built-in function hai jo do ya zyada lists/iterables 
    # ko ek saath pair bana kar loop karne ke kaam aata hai.
    for chunk,embedding in zip(chunks, embeddings):
        record = chunk.copy()
        record["embedding"] = embedding
        record["embedding_model"] = MODEL_NAME
        record["embedding_dimension"] = len(embedding)

        embedded_chunks.append(record)

    return embedded_chunks


def cosine_similarity(vector_a, vector_b) -> float:
    """
        Calculate cosine similarity between two vectors.
    """
    a = np.asarray(vector_a, dtype=np.float32)
    b = np.asarray(vector_b, dtype=np.float32)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Both inputs must be 1D vectors")
    if a.shape != b.shape:
        raise ValueError("Vectors must have the same dimensions")

    norm_a = np.linalg.norm(a)  # a=[3,4] k lie norm_a=5 aajaega
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Zero vectors cannot be compared")

    similarity = np.dot(a, b) / (norm_a * norm_b)
    return float(similarity)