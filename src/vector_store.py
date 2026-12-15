from pathlib import Path
import chromadb

# Database configuration
CHROMA_PATH = Path("data/chroma_db")
COLLECTION_NAME = "nexus_knowledge"
EMBEDDING_DIMENSION = 384

class NexusVectorStore:
    def __init__(self, persist_directory=CHROMA_PATH):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True
        )
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    def upsert_chunks(self, chunks):
        """
        Insert new chunks or update existing chunks.
        """
        if not chunks:
            return 0

        ids = []
        documents = []
        embeddings = []
        metadatas = []

        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")
            text = chunk.get("text")
            embedding = chunk.get("embedding")

            if not chunk_id:
                raise ValueError("Chunk ID is missing")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("Chunk text is missing")

            if embedding is None:
                raise ValueError("Chunk embedding is missing")

            if len(embedding) != EMBEDDING_DIMENSION:
                raise ValueError(
                    f"Expected {EMBEDDING_DIMENSION} dimensions"
                )

            ids.append(str(chunk_id))
            documents.append(text)
            embeddings.append(embedding)

            metadatas.append({
                "document_id": str(chunk.get("document_id", "")),
                "source": str(chunk.get("source", "")),
                "chunk_index": int(chunk.get("chunk_index", 0)),
                "page_numbers": ",".join(
                    map(str, chunk.get("page_numbers", []))
                ),
                "word_count": int(chunk.get("word_count", 0)),
                "embedding_model": str(
                    chunk.get("embedding_model", "")
                )
            })

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )
        return len(ids)

    def search(self,query_embedding,top_k=5,document_id=None,source=None):
        """
        Retrieve similar chunks with optional metadata filters.
        """
        if len(query_embedding) != EMBEDDING_DIMENSION:
            raise ValueError("Invalid query embedding dimension")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
    
        if self.collection.count() == 0:
            return []

        conditions = []

        if document_id:
            conditions.append({
                "document_id": str(document_id)
            })

        if source:
            conditions.append({
                "source": str(source)
            })

        if len(conditions) == 0:
            filters = None
        elif len(conditions) == 1:
            filters = conditions[0]
        else:
            filters = {"$and": conditions}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            where=filters,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved_chunks = []
        for i in range(len(results["ids"][0])):
            retrieved_chunks.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved_chunks

    def get_document_chunks(self, document_id):
        """
        Fetch all chunks belonging to one document.
        """
        return self.collection.get(
            where={"document_id": str(document_id)},
            include=["documents", "metadatas"]
        )

    def delete_document(self, document_id):
        """
        Delete all chunks of a document.
        """
        self.collection.delete(
            where={"document_id": str(document_id)}
        )

    def count(self):
        return self.collection.count()

    def clear(self):
        self.client.delete_collection(name=self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )

    def get_all_chunks(self):
        results = self.collection.get(
            include=["documents", "metadatas"]
        )

        chunks = []

        ids = results.get("ids", [])
        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        for chunk_id, document, metadata in zip(
            ids, documents, metadatas
        ):
            metadata = metadata or {}

            page_numbers = metadata.get("page_numbers", [])

            if isinstance(page_numbers, str):
                page_numbers = [
                    int(page.strip())
                    for page in page_numbers.split(",")
                    if page.strip()
                ]

            chunk = {
                "id": chunk_id,
                "text": document or "",
                **metadata,
                "page_numbers": page_numbers
            }

            chunks.append(chunk)

        return chunks