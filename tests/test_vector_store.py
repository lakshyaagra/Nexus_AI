import gc
import tempfile
import unittest
from pathlib import Path

from src.vector_store import NexusVectorStore


def make_chunk(chunk_id="chunk_1",document_id="doc_1",text="Python is useful for AI."):
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "source": "python.pdf",
        "chunk_index": 0,
        "page_numbers": [1, 2],
        "word_count": 5,
        "text": text,
        "embedding": [1.0]+[0.0]*383,
        "embedding_model": "all-MiniLM-L6-v2"
    }


class TestNexusVectorStore(unittest.TestCase):

    # Python's test runner calls setUp() automatically before every single
    # test method so each test starts with a clean, isolated database.
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory() # Creates a brand-new, empty temporary folder on your disk
        self.store = NexusVectorStore(
            persist_directory=Path(self.temp_dir.name) / "chroma_db"
        )

    # Another special unittest.TestCase lifecycle method that runs after every test
    # finishes (even if the test failed).
    
    def tearDown(self):
        if getattr(self, "store", None) is not None:
            self.store.collection = None
            self.store.client = None
            self.store = None     # Removes the Python reference to the NexusVectorStore instance.
        gc.collect()    # Forces Python's garbage collector to run immediately.
        try:
            self.temp_dir.cleanup()  # Permanently deletes the temporary folder and all ChromaDB files created.
        except PermissionError:
            pass

    def test_insert_and_count(self):
        self.store.upsert_chunks([make_chunk()])
        self.assertEqual(self.store.count(), 1)

    def test_upsert_does_not_duplicate(self):
        self.store.upsert_chunks([make_chunk()])
        self.store.upsert_chunks([make_chunk(text="Updated Python content.")])
        self.assertEqual(self.store.count(), 1)
        records = self.store.get_document_chunks("doc_1")
        self.assertEqual(records["documents"][0],"Updated Python content.")

    def test_search_returns_results(self):
        self.store.upsert_chunks([make_chunk()])
        results = self.store.search([1.0]+[0.0]*383,top_k=1)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0]["chunk_id"],"chunk_1")

    def test_document_filter(self):
        self.store.upsert_chunks([
            make_chunk("chunk_1", "doc_1"),
            make_chunk("chunk_2", "doc_2")
        ])
        results=self.store.search(
            [1.0]+[0.0]*383,top_k=5,document_id="doc_1"
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["metadata"]["document_id"],"doc_1")

    def test_get_document_chunks(self):
        self.store.upsert_chunks([
            make_chunk("chunk_1", "doc_1"),
            make_chunk("chunk_2", "doc_1")
        ])
        result=self.store.get_document_chunks("doc_1")
        self.assertEqual(len(result["ids"]), 2)

    def test_delete_document(self):
        self.store.upsert_chunks([
            make_chunk("chunk_1", "doc_1"),
            make_chunk("chunk_2", "doc_2")
        ])
        self.store.delete_document("doc_1")
        self.assertEqual(self.store.count(), 1)

    def test_empty_upsert(self):
        self.assertEqual(self.store.upsert_chunks([]), 0)
        self.assertEqual(self.store.count(), 0)

    def test_invalid_embedding_dimension(self):
        chunk = make_chunk()
        chunk["embedding"] = [1.0,0.0] # only 2 dimensions instead of 384
        with self.assertRaises(ValueError):
            self.store.upsert_chunks([chunk])

    def test_missing_chunk_id(self):
        chunk = make_chunk()
        chunk["chunk_id"] = ""
        with self.assertRaises(ValueError):
            self.store.upsert_chunks([chunk])

    def test_persistence_after_reopening(self):
        path = Path(self.temp_dir.name) / "persistent_db"

        first_store = NexusVectorStore(path)  # Create object as local variable
        first_store.upsert_chunks([make_chunk()])
        first_store = None
        gc.collect()

        second_store = NexusVectorStore(path)   # Create object as local variable
        self.assertEqual(second_store.count(), 1)
        second_store = None
        gc.collect()


if __name__ == "__main__":
    unittest.main()
