
from typing import Any

from ai_services.chunking_service import ChunkingService
from ai_services.embedding_service import EmbeddingService


class IndexingService:

    def __init__(
        self,
        collection: Any,
        chunking_service: ChunkingService | None = None,
        embedding_service: EmbeddingService | None = None,
    ):
        self.collection = collection

        self.chunking_service = (
            chunking_service or ChunkingService()
        )

        self.embedding_service = (
            embedding_service or EmbeddingService()
        )

    def index_page(
        self,
        page_id: int | str,
        url: str,
        title: str,
        text: str,
    ) -> dict:

        if not url or not url.strip():
            raise ValueError("Page URL cannot be empty")

        if not text or not text.strip():
            raise ValueError("Page content cannot be empty")

        page_id = str(page_id)

       
        chunks = self.chunking_service.chunk_text(text)

        if not chunks:
            return {
                "page_id": page_id,
                "status": "skipped",
                "reason": "No chunks generated",
                "chunks_indexed": 0,
            }

        
        embeddings = self.embedding_service.embed_documents(
            chunks
        )

        if len(chunks) != len(embeddings):
            raise RuntimeError(
                "Chunk and embedding count mismatch"
            )

        
        chunk_ids = [
            f"{page_id}_chunk_{i}"
            for i in range(len(chunks))
        ]

        
        metadatas = [
            {
                "page_id": page_id,
                "url": url,
                "title": title or "",
                "chunk_index": i,
            }
            for i in range(len(chunks))
        ]

        
        self.collection.upsert(
            ids=chunk_ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return {
            "page_id": page_id,
            "status": "success",
            "chunks_indexed": len(chunks),
            "embedding_dimension": (
                self.embedding_service.EMBEDDING_DIMENSION
            ),
        }
