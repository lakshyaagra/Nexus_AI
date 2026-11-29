import unittest
import fitz
from src.pdf_loader import (clean_text,extract_pdf_pages)

def create_test_pdf()->bytes:
    doc=fitz.open()
    page1=doc.new_page()
    page1.insert_text((72,72),"Nexus RAG Testing")
    page2=doc.new_page()
    page2.insert_text((72,72),"Embeddings and Retrieval")

    pdf_bytes=doc.tobytes()
    doc.close()
    return pdf_bytes

class TestPDFLoader(unittest.TestCase):
    def test_clean_text(self):
        text="Hello     World\n\n\n Python"
        cleaned=clean_text(text)
        self.assertEqual(cleaned,"Hello World\n\n Python")

    def test_extract_pages(self):
        pdf_bytes=create_test_pdf()
        result=extract_pdf_pages(pdf_bytes,"test.pdf")
        
        self.assertEqual(result["status"],"success")
        self.assertEqual(result["pages"][0]['page_number'],1)
        self.assertEqual(result["pages"][1]['page_number'],2)

        self.assertIn("Nexus RAG Testing",result["pages"][0]["text"])
        self.assertIn("Embeddings and Retrieval",result["pages"][1]["text"])

    def test_empty_pdf_bytes(self):
        result=extract_pdf_pages(b"","empty.pdf")
        self.assertEqual(result["status"],"error")

    def test_invalid_pdf_bytes(self):
        result=extract_pdf_pages(b"not a valid pdf byte","invalid.pdf")
        self.assertEqual(result["status"],"error")

if __name__=="__main__":
    unittest.main()