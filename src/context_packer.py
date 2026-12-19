class ContextPacker:

    def __init__(self, token_counter):
        """
        token_counter:
            A function that accepts a string and returns
            its token count for the target LLM.
        """
        self.token_counter = token_counter

    @staticmethod
    def _get_text(chunk):
        text = chunk.get("text")

        if text is None:
            text = chunk.get("page_content", "")

        return text

    @staticmethod
    def _format_chunk(chunk, index):
        text = ContextPacker._get_text(chunk)

        source = chunk.get("source", "Unknown source")
        pages = chunk.get("page_numbers", "Unknown")

        return (
            f"[S{index}] Source: {source}\n"
            f"Pages: {pages}\n"
            f"Content:\n{text}"
        )

    def pack(self,chunks,max_tokens):

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        selected_chunks = []
        formatted_chunks = []
        skipped_chunks = []

        for chunk in chunks:

            chunk_text = self._get_text(chunk)

            if not chunk_text.strip():
                skipped_chunks.append(chunk)
                continue

            next_index = len(selected_chunks) + 1

            formatted_chunk = self._format_chunk(chunk,next_index)

            # Include separator and all previous context
            # when counting the proposed packed context.
            proposed_context = "\n\n".join(
                formatted_chunks + [formatted_chunk]
            )

            token_count = self.token_counter(
                proposed_context
            )

            if token_count <= max_tokens:
                selected_chunks.append(chunk)
                formatted_chunks.append(formatted_chunk)

            else:
                skipped_chunks.append(chunk)

        final_context = "\n\n".join(formatted_chunks)
        used_tokens = self.token_counter(final_context)

        return {
            "context": final_context,
            "chunks": selected_chunks,
            "skipped_chunks": skipped_chunks,
            "used_tokens": used_tokens,
            "max_tokens": max_tokens
        }
