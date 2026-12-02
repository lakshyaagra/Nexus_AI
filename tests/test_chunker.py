import unittest
from src.chunker import chunk_pages


def make_pages(text, page_number=1):
    return [
        {
            "document_id": "test-document",
            "source": "test.pdf",
            "page_number": page_number,
            "text": text
        }
    ]

class TestChunker(unittest.TestCase):
    def test_empty_pages(self):
        result = chunk_pages([])
        self.assertEqual(result, [])

    def test_single_chunk(self):
        pages = make_pages("one two three four five")
        chunks = chunk_pages(pages,chunk_size=10,overlap=2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["word_count"],5)

    def test_multiple_chunks(self):
        text = " ".join(
            f"word{i}" for i in range(1, 21)
        )
        pages = make_pages(text)
        chunks = chunk_pages(pages,chunk_size=10,overlap=2)
        self.assertEqual(len(chunks), 3)

    def test_overlap(self):
        text = " ".join(
            f"word{i}" for i in range(1, 21)
        )

        pages = make_pages(text)
        chunks = chunk_pages(pages, chunk_size=10, overlap=2)

        first_words = chunks[0]["text"].split()
        second_words = chunks[1]["text"].split()

        self.assertEqual(first_words[-2:],second_words[:2])

    def test_chunk_size_limit(self):
        text = " ".join(
            f"word{i}" for i in range(1, 26)
        )
        pages = make_pages(text)
        chunks = chunk_pages(pages, chunk_size=10, overlap=3)

        for chunk in chunks:
            self.assertLessEqual(chunk["word_count"], 10)

    def test_page_metadata_preservation(self):
        pages = [
            {
                "document_id": "doc1",
                "source": "notes.pdf",
                "page_number": 1,
                "text": "one two three four"
            },
            {
                "document_id": "doc1",
                "source": "notes.pdf",
                "page_number": 2,
                "text": "five six seven eight"
            }
        ]

        chunks = chunk_pages(pages, chunk_size=6, overlap=2)
        self.assertEqual(chunks[0]["page_numbers"],[1, 2])

    def test_invalid_chunk_size(self):

        pages = make_pages("one two three")
        with self.assertRaises(ValueError):
            chunk_pages(pages,chunk_size=0,overlap=0)

    def test_invalid_overlap(self):

        pages = make_pages("one two three")
        with self.assertRaises(ValueError):
            chunk_pages(pages,chunk_size=5,overlap=5)

    def test_chunk_ids_are_generated(self):
        pages = make_pages("one two three four five")
        chunks = chunk_pages(pages,chunk_size=3,overlap=1)

        self.assertTrue(all(chunk["chunk_id"] for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
