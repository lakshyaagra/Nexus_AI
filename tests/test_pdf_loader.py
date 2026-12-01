import unittest
import fitz
from src.pdf_loader import (clean_text,extract_pdf_pages)

def create_test_pdf()->bytes:
    doc=fitz.open()
    page1=doc.new_page()
    page1.insert_text((72,72),"Nexus RAG Testing")
    page2=doc.new_page()
    page2.insert_text((72,72),"Embeddings and Retrieval")
    page3=doc.new_page()
    page3.insert_text((72,72),"Short")
    page4=doc.new_page()  # A Blank Page

    pdf_bytes=doc.tobytes()
    doc.close()
    return pdf_bytes

class TestPDFLoader(unittest.TestCase):
    def test_clean_text(self):
        text="Hello     World\n\n\n Python"
        cleaned=clean_text(text)
        self.assertEqual(cleaned,"Hello World\n\n Python")
    
    def test_unicode_normalization(self):
        text = "Cafe\u0301"
        cleaned = clean_text(text)
        self.assertEqual(cleaned,"Café")

    def test_line_endings(self):
        text = "Hello\r\nWorld\rPython"
        cleaned = clean_text(text)
        self.assertEqual(cleaned,"Hello\nWorld\nPython")


    def test_extract_pages(self):
        pdf_bytes=create_test_pdf()
        result=extract_pdf_pages(pdf_bytes,"test.pdf")
        
        self.assertEqual(result["status"],"success")
        self.assertEqual(result["total_pages"],4)
        self.assertEqual(result["pages"][0]['page_number'],1)
        self.assertEqual(result["pages"][1]['page_number'],2)

        self.assertIn("Nexus RAG Testing",result["pages"][0]["text"])
        self.assertIn("Embeddings and Retrieval",result["pages"][1]["text"])

    def test_document_metadata(self):
        pdf_bytes = create_test_pdf()
        result = extract_pdf_pages(pdf_bytes,"test.pdf")

        self.assertEqual(result["source"],"test.pdf")
        self.assertEqual(result["file_type"],"pdf")
        self.assertEqual(result["file_size_bytes"],len(pdf_bytes))
        self.assertEqual(len(result["document_id"]),64)  # SHA-256 hash length

    def test_word_and_character_counts(self):
        pdf_bytes = create_test_pdf()
        result = extract_pdf_pages(pdf_bytes,"test.pdf")

        page = result["pages"][0]

        self.assertEqual(page["word_count"],len(page["text"].split()))
        self.assertEqual(page["char_count"],len(page["text"]))

    def test_low_text_detection(self):
        pdf_bytes = create_test_pdf()
        result = extract_pdf_pages(pdf_bytes,"test.pdf")

        self.assertIn(3,result["low_text_pages"])

    def test_empty_page_detection(self):
        pdf_bytes = create_test_pdf()
        result = extract_pdf_pages(pdf_bytes,"test.pdf")

        self.assertIn(4,result["empty_pages"])
        self.assertTrue(result["pages"][3]["is_empty"])

    def test_empty_pdf_bytes(self):
        result=extract_pdf_pages(b"","empty.pdf")
        self.assertEqual(result["status"],"error")

    def test_invalid_pdf_bytes(self):
        result=extract_pdf_pages(b"not a valid pdf byte","invalid.pdf")
        self.assertEqual(result["status"],"error")

if __name__=="__main__":
    unittest.main()