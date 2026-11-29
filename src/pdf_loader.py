import fitz
import re
import hashlib

def clean_text(text:str)->str:
    """
    Normalize extracted text without removing
    meaningful paragraph breaks.
    """

    # Remove Null Characters
    text=text.replace("\x00","")

    # Remove spaces and tabs
    text=re.sub(r"[ \t]+"," ",text)

    # Remove spaces before newline
    text=re.sub(r" +\n","\n",text)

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

                page_data={
                    "document_id":document_id,
                    "source":filename,
                    "page_number":page_index+1,
                    "text":extracted_text,
                    "char_count":len(extracted_text)
                }
                pages.append(page_data)

            empty_pages=[
                page['page_number']
                for page in pages
                if not page["text"]
            ]

            return {
                "status":"success",
                "document_id":document_id,
                "source":filename,
                "total_pages":len(pages),
                "pages":pages,
                "empty_pages":empty_pages
            }
    except Exception as exc:
        return{
            "status":"error",
            "message":f"PDF extraction failed:{exc}",
            "pages":[]
        }
