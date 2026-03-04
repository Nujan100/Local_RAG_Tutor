import argparse
from pathlib import Path

from rag import RAGTutor


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless CLI for the local RAG tutor.")
    parser.add_argument("--ingest", type=str, default="learning_materials", help="PDF file or folder to ingest")
    parser.add_argument("--db", type=str, default="vector_store", help="Chroma persistence directory")
    parser.add_argument("--model", type=str, default="tutor", help="Ollama chat model (e.g. tutor, qwen3:8b)")
    parser.add_argument("--embed", type=str, default="nomic-embed-text", help="Ollama embedding model")
    args = parser.parse_args()

    tutor = RAGTutor(db_dir=args.db, llm_model=args.model, embed_model=args.embed)

    ingest_path = Path(args.ingest)
    if ingest_path.exists():
        stats = tutor.ingest(str(ingest_path))
        print(f"Ingested: {stats['pdfs']} PDFs, added {stats['added_chunks']} chunks")
    else:
        print(f"Skip ingest (not found): {ingest_path}")

    print("\nType questions. Ctrl+C to exit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except EOFError:
            break
        if not q:
            continue
        a, chunks = tutor.answer(q, k=4)
        print("\nAssistant:\n" + a)
        if chunks:
            print("\nSources:")
            for i, c in enumerate(chunks, start=1):
                src = Path(c.source).name
                page = f" p.{c.page}" if c.page is not None else ""
                print(f"- [{i}] {src}{page}")
        print()


if __name__ == "__main__":
    main()

