import re

def normalize_pages(value):
    """
    Convert page_numbers into a list of page numbers.
    Supports lists and comma-separated strings.
    """

    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, str):
        return [
            int(page.strip())
            for page in value.split(",")
            if page.strip().isdigit()
        ]
    if isinstance(value, (list, tuple)):
        return [
            int(page)
            for page in value
            if str(page).isdigit()
        ]

    return []

def prepare_citation_context(retrieved_chunks):

    sources = []
    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):

        metadata = chunk.get("metadata") or {}

        # Support both flattened and nested metadata.
        source = chunk.get("source") or metadata.get("source")
        pages = chunk.get("page_numbers")

        if pages is None:
            pages = metadata.get("page_numbers")
        if pages is None:
            pages = chunk.get("page_number")
        if pages is None:
            pages = metadata.get("page_number")

        document_id = (
            chunk.get("document_id")
            or metadata.get("document_id")
        )

        chunk_index = (
            chunk.get("chunk_index")
            or metadata.get("chunk_index")
        )

        text = chunk.get("text") or chunk.get("document")

        if not text or not source:
            continue

        citation_id = f"S{index}"
        page_numbers = normalize_pages(pages)

        source_info = {
            "citation_id": citation_id,
            "source": source,
            "page_numbers": page_numbers,
            "document_id": document_id,
            "chunk_index": chunk_index
        }

        sources.append(source_info)
        page_label = (
            ", ".join(map(str, page_numbers))
            if page_numbers
            else "Not available"
        )

        context_parts.append(
            f"""
[{citation_id}]
Source: {source}
Pages: {page_label}
Content:
{text}
"""
        )

    context = "\n\n".join(context_parts)

    return context, sources

def extract_citation_ids(answer):

    return set(
        re.findall(r"\[(S\d+)\]", answer)
    )

def validate_citations(answer, sources):

    valid_ids = {
        source["citation_id"]
        for source in sources
    }
    cited_ids = extract_citation_ids(answer)
    invalid_ids = cited_ids - valid_ids

    return {
        "valid": len(invalid_ids) == 0,
        "cited_ids": sorted(cited_ids),
        "invalid_ids": sorted(invalid_ids)
    }

def get_cited_sources(answer, sources):

    cited_ids = extract_citation_ids(answer)
    return [
        source
        for source in sources
        if source["citation_id"] in cited_ids
    ]
