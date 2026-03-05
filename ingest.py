import logging
import time
from src.core.config import settings
from src.ingestion.repo_analyzer import RepoContentAnalyzer
from src.ingestion.chunker import MarkdownChunker
from src.core.vector_store import VectorDatabaseManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    print("=" * 50)
    print("BC FitGap - Ingestion Pipeline")
    print("=" * 50)

    start = time.time()

    # 1. Bileşenleri başlat
    print("\n[1/4] Initializing components...")
    analyzer = RepoContentAnalyzer(settings.REPO_PATH, settings.DOCS_ROOT_FOLDER)
    chunker = MarkdownChunker(settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    vector_db = VectorDatabaseManager()

    # 2. Repo tara
    print("\n[2/4] Scanning BC repository...")
    files = analyzer.scan_repository()
    print(f"Found {len(files)} files.")

    if not files:
        print("No files found. Check REPO_PATH in config.")
        return

    # 3. Chunk ve index
    print(f"\n[3/4] Chunking and indexing...")
    all_chunks = []
    for i, file_meta in enumerate(files):
        if i % 100 == 0:
            print(f"  Processing {i}/{len(files)}...")
        try:
            chunks = chunker.split_document(
                file_meta['raw_content'],
                {k: v for k, v in file_meta.items() if k != 'raw_content'}
            )
            all_chunks.extend(chunks)
        except Exception as e:
            logger.error(f"Error chunking {file_meta['filename']}: {e}")

    print(f"  Total chunks: {len(all_chunks)}")

    # 4. Vector DB'ye kaydet
    print(f"\n[4/4] Saving to ChromaDB...")
    vector_db.add_documents(all_chunks, batch_size=100)

    # Verification
    print("\n--- Verification ---")
    results = vector_db.hybrid_search("invoice posting general ledger", k=3)
    for i, doc in enumerate(results):
        print(f"Result {i+1}: {doc.metadata.get('filename')} | {doc.page_content[:100]}...")

    stats = vector_db.get_collection_stats()
    print(f"\nTotal chunks in DB: {stats['total_chunks']}")

    elapsed = time.time() - start
    print(f"\nDone! Total time: {elapsed/60:.1f} minutes")

if __name__ == "__main__":
    main()
