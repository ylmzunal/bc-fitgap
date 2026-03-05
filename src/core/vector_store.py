import logging
from typing import List, Dict
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from src.core.config import settings

logger = logging.getLogger(__name__)

class VectorDatabaseManager:

    def __init__(self):
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME}")

        model_kwargs = {
            'device': settings.EMBEDDING_DEVICE,
            'trust_remote_code': False
        }
        encode_kwargs = {
            'normalize_embeddings': True
        }

        self.embedding_fn = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL_NAME,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
            show_progress=True
        )

        self.db = Chroma(
            persist_directory=settings.CHROMA_PERSIST_DIR,
            embedding_function=self.embedding_fn,
            collection_name=settings.COLLECTION_NAME
        )

        self.bm25 = None
        self.doc_store: Dict[str, Document] = {}
        self.doc_ids = []
        self._initialize_bm25()

    def _initialize_bm25(self):
        try:
            existing = self.db.get()
            if existing['documents']:
                logger.info(f"Building BM25 index ({len(existing['documents'])} docs)...")
                tokenized_corpus = []
                for i, doc_text in enumerate(existing['documents']):
                    doc_id = existing['ids'][i]
                    metadata = existing['metadatas'][i] if existing['metadatas'] else {}
                    tokenized_corpus.append(doc_text.lower().split())
                    self.doc_store[doc_id] = Document(
                        page_content=doc_text,
                        metadata=metadata
                    )
                self.bm25 = BM25Okapi(tokenized_corpus)
                self.doc_ids = existing['ids']
                logger.info("BM25 index ready.")
            else:
                logger.warning("Database empty, BM25 not built.")
        except Exception as e:
            logger.error(f"BM25 init error: {e}")

    def add_documents(self, documents: List[Document], batch_size: int = 100):
        if not documents:
            return
        total = len(documents)
        logger.info(f"Adding {total} documents (batch size: {batch_size})...")
        for i in range(0, total, batch_size):
            batch = documents[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total + batch_size - 1) // batch_size
            logger.info(f"Batch {batch_num}/{total_batches}...")
            try:
                self.db.add_documents(batch)
            except Exception as e:
                logger.error(f"Batch {batch_num} error: {e}")
        self._initialize_bm25()
        logger.info("Indexing complete.")

    def hybrid_search(self, query: str, k: int = 6) -> List[Document]:
        if not self.bm25:
            return self.db.similarity_search(query, k=k)

        # Dense search
        vector_results = self.db.similarity_search_with_score(query, k=k)

        # Sparse search
        tokenized_query = query.lower().split()
        bm25_top_n = self.bm25.get_top_n(tokenized_query, self.doc_ids, n=k)

        # RRF fusion
        rrf_scores = {}
        for rank, (doc, score) in enumerate(vector_results):
            key = doc.page_content[:100]
            if key not in rrf_scores:
                rrf_scores[key] = {"score": 0, "doc": doc}
            rrf_scores[key]["score"] += 1 / (rank + 60)

        for rank, doc_id in enumerate(bm25_top_n):
            doc = self.doc_store.get(doc_id)
            if not doc:
                continue
            key = doc.page_content[:100]
            if key not in rrf_scores:
                rrf_scores[key] = {"score": 0, "doc": doc}
            rrf_scores[key]["score"] += 1 / (rank + 60)

        sorted_results = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in sorted_results[:k]]

    def get_collection_stats(self) -> dict:
        count = self.db._collection.count()
        return {"total_chunks": count, "collection": settings.COLLECTION_NAME}
