import hashlib

def chunk_pages(pages: list[dict],chunk_size: int = 200,overlap: int = 40)->list[dict]:
    """
    Create word-based chunks from extracted PDF pages.

    Each chunk preserves document and page metadata.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    if not pages:
        return []

    # Collect words along with their source page numbers.
    words_with_pages = []
    for page in pages:

        text = page.get("text", "").strip()

        if not text:
            continue

        words = text.split()

        for word in words:
            words_with_pages.append(
                (word, page["page_number"])
            )

    if not words_with_pages:
        return []

    chunks = []

    step = chunk_size - overlap
    start = 0
    chunk_index = 0

    while start<len(words_with_pages):

        end=min(start+chunk_size,len(words_with_pages))

        selected_words = words_with_pages[start:end]
        chunk_text = " ".join(
            word for word, page_number in selected_words
        )
        page_numbers = sorted({
            page_number
            for word, page_number in selected_words
        })

        document_id = pages[0].get("document_id", "")

        chunk_identity = (f"{document_id}:{chunk_index}:{chunk_text}")

        chunk_id = hashlib.sha256(chunk_identity.encode("utf-8")).hexdigest()

        chunk = {
            "chunk_id": chunk_id,
            "document_id": document_id,
            "source": pages[0].get("source", ""),
            "chunk_index": chunk_index,
            "text": chunk_text,
            "word_count": len(selected_words),
            "start_word": start,
            "end_word": end,
            "page_numbers": page_numbers
        }

        chunks.append(chunk)
        chunk_index += 1

        # Stop when the final chunk has been generated.
        if end == len(words_with_pages):
            break

        start += step

    return chunks
