import fitz
import re
import hashlib
import unicodedata

def clean_text(text: str) -> str:
    """
    Conservatively normalize extracted PDF text.
    """

    # Normalize Unicode representation
    text=unicodedata.normalize("NFC",text)

    # Normalize line endings
    text=text.replace("\r\n","\n")
    text=text.replace("\r","\n")

    # Remove null characters
    text=text.replace("\x00","")

    # Remove unwanted control characters,
    # but preserve newline and tab.
    text="".join(
        char
        for char in text
        if char=="\n"
        or char=="\t"
        or not unicodedata.category(char).startswith("C")
    )

    # Normalize horizontal whitespace
    text=re.sub(r"[^\S\n]+"," ",text)

    # Remove spaces at the beginning of lines
    text=re.sub(r" *\n","\n",text)

    # Reduce excessive blank lines
    text=re.sub(r"\n{3,}","\n\n",text)

    return text.strip()

def extract_pdf_pages(pdf_bytes:bytes,filename:str)->dict:
    if not pdf_bytes:
        return {
            "status":"error",
            "message":"PDF is empty",
            "pages":[]
        }

    try:
        with fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        ) as pdf:
            document_id=hashlib.sha256(pdf_bytes).hexdigest()
            pages=[]
            for page_index,page in enumerate(pdf):
                raw_text=page.get_text("text")
                extracted_text=clean_text(raw_text)
                word_count=len(extracted_text.split())
                page_data={
                    "document_id":document_id,
                    "source":filename,
                    "file_type": "pdf",
                    "page_number":page_index+1,
                    "text":extracted_text,
                    "char_count":len(extracted_text),
                    "word_count": word_count,
                    "is_empty": not extracted_text
                }
                pages.append(page_data)

            empty_pages=[
                page['page_number']
                for page in pages
                if not page["text"]
            ]

            low_text_pages=[
                page["page_number"]
                for page in pages
                if (not page["is_empty"] and page["char_count"]<50)
            ]

            total_chars=sum(page["char_count"] for page in pages)
            total_words=sum(page["word_count"] for page in pages)

            warnings=[]
            if empty_pages:
                warnings.append(
                    "Text was not extracted from "
                    "some pages. They may be blank "
                    "or image-based."
                )
            
            if low_text_pages:
                warnings.append(
                    "Some pages contain very little "
                    "extracted text and may need inspection."
                )

            if total_chars == 0:
                warnings.append(
                    "No text was extracted from the document."
                )

            return {
                "status": "success",
                "document_id": document_id,
                "source": filename,
                "file_type": "pdf",
                "file_size_bytes": len(pdf_bytes),
                "total_pages": len(pages),
                "total_chars": total_chars,
                "total_words": total_words,
                "empty_pages": empty_pages,
                "low_text_pages": low_text_pages,
                "warnings": warnings,
                "pages": pages
            }
    except Exception as exc:
        return{
            "status":"error",
            "message":f"PDF extraction failed:{exc}",
            "pages":[]
        }
