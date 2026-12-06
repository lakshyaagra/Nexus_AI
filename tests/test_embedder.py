import unittest
import numpy as np

from src.embedder import (embed_texts,embed_chunks,cosine_similarity,EMBEDDING_DIMENSION)

class FakeEmbeddingModel:
    def encode(self,texts,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False):
        vectors=[]
        for text in texts:
            value=float(len(text))
            vector=np.array([value, 1.0, 2.0], dtype=np.float32)
            if normalize_embeddings:
                vector=vector/np.linalg.norm(vector)

            vectors.append(vector)

        return np.array(vectors)

class TestEmbedder(unittest.TestCase):
    def setUp(self):
        self.model = FakeEmbeddingModel()

    def test_empty_texts(self):
        self.assertEqual(embed_texts([], model=self.model), [])

    def test_embedding_count(self):
        texts = ["Python is useful", "AI is interesting"]
        vectors = embed_texts(texts, model=self.model)
        self.assertEqual(len(vectors), 2)

    def test_embedding_is_a_list(self):
        vectors = embed_texts(["Python programming"],model=self.model)
        self.assertIsInstance(vectors[0], list)

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            embed_texts(["Python",""], model=self.model)

    def test_chunk_metadata_preserved(self):
        chunks = [{
            "chunk_id": "chunk-1",
            "text": "Python programming",
            "page_numbers": [1]
        }]
        result=embed_chunks(chunks, model=self.model)
        self.assertEqual(result[0]["chunk_id"],"chunk-1")
        self.assertEqual(result[0]["page_numbers"],[1])
        self.assertIn("embedding",result[0])

    def test_cosine_similarity_identical_vectors(self):
        score=cosine_similarity([1,0],[1,0])
        self.assertAlmostEqual(score,1.0)

    def test_cosine_similarity_orthogonal_vectors(self):
        score=cosine_similarity([1,0],[0,1])
        self.assertAlmostEqual(score,0.0)

    def test_cosine_similarity_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1,2],[1,2,3])

    def test_cosine_similarity_zero_vector(self):
        with self.assertRaises(ValueError):
            cosine_similarity([0,0],[1,1])


if __name__=="__main__":
    unittest.main()