import unittest
from unittest.mock import patch  # patch, a context manager used to temporarily replace a function or object

from src.retriever import NexusRetriever

class FakeVectorStore:
    
    def __init__(self):
        self.received_embedding = None
        self.received_top_k = None
        self.received_document_id = None

    def search(self,query_embedding,top_k=5,document_id=None,source=None):

        self.received_embedding = query_embedding
        self.received_top_k = top_k
        self.received_document_id = document_id
        self.received_source = source
        
        return [
            {
                "chunk_id": "chunk_1",
                "text": "Machine learning uses data.",
                "metadata": {
                    "source": "ml.pdf",
                    "page_numbers": "1"
                },
                "distance": 0.2
            }
        ]

class TestNexusRetriever(unittest.TestCase):

    def test_retrieve_returns_similarity(self):
        store = FakeVectorStore()
        # Temporarily replaces embed_texts inside src.retriever so calling 
        # embed_texts([query]) immediately returns [[0.1, 0.2, 0.3]]
        with patch(
            "src.retriever.embed_texts",
            return_value=[[0.1, 0.2, 0.3]]
        ):
            retriever = NexusRetriever(store)

            results = retriever.retrieve(
                "What is machine learning?",
                top_k=3
            )

        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0]["similarity"], 0.8)

    def test_query_embedding_is_sent_to_store(self):
        store = FakeVectorStore()
        with patch(
            "src.retriever.embed_texts",
            return_value=[[0.1, 0.2, 0.3]]
        ):
            retriever = NexusRetriever(store)
            retriever.retrieve("Explain AI", top_k=4)

        self.assertEqual(store.received_embedding, [0.1, 0.2, 0.3])
        self.assertEqual(store.received_top_k, 4)

    def test_document_filter_is_passed(self):
        store = FakeVectorStore()
        with patch(
            "src.retriever.embed_texts",
            return_value=[[0.1, 0.2, 0.3]]
        ):
            retriever = NexusRetriever(store)

            retriever.retrieve(
                "Explain AI",
                document_id="doc_123"
            )

        self.assertEqual(store.received_document_id, "doc_123")

    def test_source_filter_is_passed(self):
        store = FakeVectorStore()
        with patch(
            "src.retriever.embed_texts",
            return_value=[[0.1, 0.2, 0.3]]
        ):
            retriever = NexusRetriever(store)

            retriever.retrieve(
                "Explain AI",
                source="ml.pdf"
            )
    
        self.assertEqual(store.received_source, "ml.pdf")

    def test_invalid_query(self):
        retriever = NexusRetriever(FakeVectorStore())
        for query in ["", "   ", None, 123]:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    retriever.retrieve(query)

    def test_invalid_top_k(self):
        retriever = NexusRetriever(FakeVectorStore())
        for top_k in [0, -1, 1.5, True]:
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    retriever.retrieve("Explain AI", top_k=top_k)

    def test_empty_results(self):

        # class EmptyStore:: Defines a local stub store whose search() method returns [].
        # Patches embed_texts, initializes NexusRetriever(EmptyStore()), and calls retriever.retrieve("Explain AI").
        class EmptyStore:
            def search(self, query_embedding, top_k=5, document_id=None,source=None):
                return []

        with patch(
            "src.retriever.embed_texts",
            return_value=[[0.1, 0.2, 0.3]]
        ):
            retriever = NexusRetriever(EmptyStore())
            results = retriever.retrieve("Explain AI")

        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()