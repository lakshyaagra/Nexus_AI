import unittest
from src.rag_pipeline import run_rag_pipeline

class TestRagPipeline(unittest.TestCase):

    def test_valid_query(self):
        result = run_rag_pipeline("What is RAG?")

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["query"], "What is RAG?")
        self.assertEqual(result["retrieved_chunks"], [])
        self.assertIsNone(result["answer"])

    def test_empty_query(self):
        result = run_rag_pipeline("")

        self.assertEqual(result["status"], "error")

    def test_spaces_query(self):
        result = run_rag_pipeline("   ")

        self.assertEqual(result["status"], "error")


if __name__ == "__main__":
    unittest.main()