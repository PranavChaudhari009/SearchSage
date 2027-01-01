
from typing import Any

from ai_services.embedding_service import EmbeddingService


class RetrievalService:

    def __init__(
        self,
        collection: Any,
        embedding_service: EmbeddingService | None = None,
    ):
        self.collection = collection

        self.embedding_service = (
            embedding_service or EmbeddingService()
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:

        if not query or not query.strip():
            return []

        if top_k <= 0:
            return []

        query = query.strip()

        # Generate embedding for the user's query
        query_embedding = self.embedding_service.embed_text(query)

        # Search ChromaDB for similar documents
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]

        retrieved_chunks = []

        for doc_id, document, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        ):
            retrieved_chunks.append(
                {
                    "id": doc_id,
                    "document": document,
                    "metadata": metadata or {},
                    "distance": distance,
                }
            )

        return retrieved_chunks

    def retrieve_by_page(
        self,
        page_id: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:

        if not page_id or top_k <= 0:
            return []

        results = self.collection.get(
            where={"page_id": str(page_id)},
            limit=top_k,
            include=[
                "documents",
                "metadatas",
            ],
        )

        retrieved_chunks = []

        ids = results.get("ids", [])
        documents = results.get("documents", [])
        metadatas = results.get("metadatas", [])

        for doc_id, document, metadata in zip(
            ids,
            documents,
            metadatas,
        ):
            retrieved_chunks.append(
                {
                    "id": doc_id,
                    "document": document,
                    "metadata": metadata or {},
                }
            )

        return retrieved_chunks

