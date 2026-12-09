import argparse
import logging

logger = logging.getLogger(__name__)


def ingest() -> int:
    """Execute the data ingestion phase."""
    from config import settings
    from ingestion import load_and_chunk_documents

    chunks = load_and_chunk_documents(
        data_dir=settings.data_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        logger.error("No chunks generated. Ensure valid PDFs exist in %s.", settings.data_dir)
        return 1

    from vector_store import VectorStoreManager

    manager = VectorStoreManager(settings.embedding_model_id)
    manager.build_and_save_index(chunks, settings.db_path)
    return 0


def chat() -> int:
    """Initialize the RAG backend and start an interactive prompt."""
    from config import settings

    if not settings.db_path.exists():
        logger.error("FAISS index not found. Please run '--ingest' first.")
        return 1

    from rag_chain import build_rag_chain
    from vector_store import VectorStoreManager

    manager = VectorStoreManager(settings.embedding_model_id)
    vector_store = manager.load_index(settings.db_path)
    retriever = vector_store.as_retriever(search_kwargs={"k": settings.retriever_k})
    rag_chain = build_rag_chain(retriever, settings.llm_model_id)

    print("Local RAG System Online. Type 'exit' or 'quit' to stop.")

    while True:
        try:
            query = input("\nUser: ")
        except (EOFError, KeyboardInterrupt):
            return 0

        if query.strip().lower() in {"quit", "exit"}:
            return 0

        try:
            response = rag_chain.invoke({"input": query})
            print(f"\nAssistant: {response['answer']}")
        except KeyboardInterrupt:
            return 0
        except Exception as error:
            logger.error("Generation error: %s", error)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local RAG Pipeline Backend")
    parser.add_argument("--ingest", action="store_true", help="Parse PDFs and build the FAISS index")
    parser.add_argument("--chat", action="store_true", help="Launch the local terminal chat interface")
    args = parser.parse_args(argv)

    if args.ingest:
        return ingest()
    if args.chat:
        return chat()
    parser.print_help()
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - [%(name)s] - %(message)s")
    raise SystemExit(main())
