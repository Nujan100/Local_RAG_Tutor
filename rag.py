from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()

def _sanitize_text(text: str) -> str:
    # Some PDFs can yield strings containing surrogate code points, which break JSON encoding
    # when sending requests to Ollama/httpx.
    return text.encode("utf-8", errors="replace").decode("utf-8", errors="strict")


@dataclass(frozen=True)
class RetrievedChunk:
    content: str
    source: str
    page: Optional[int]


class RAGTutor:
    def __init__(
        self,
        *,
        db_dir: str | os.PathLike = "vector_store",
        llm_model: str = "tutor",
        embed_model: str = "nomic-embed-text",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.db_dir = Path(db_dir)
        self.embeddings = OllamaEmbeddings(model=embed_model)
        self.llm = OllamaLLM(model=llm_model)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self._db: Optional[Chroma] = None

    def _ensure_db(self) -> Chroma:
        if self._db is not None:
            return self._db
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self._db = Chroma(persist_directory=str(self.db_dir), embedding_function=self.embeddings)
        return self._db

    def _load_pdf(self, pdf_path: Path) -> list[Document]:
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        for d in docs:
            d.metadata = dict(d.metadata or {})
            d.metadata.setdefault("source", str(pdf_path))
            if "page" in d.metadata:
                # normalize to int when possible
                try:
                    d.metadata["page"] = int(d.metadata["page"])
                except Exception:
                    pass
        return docs

    def _iter_pdfs(self, path: Path) -> Iterable[Path]:
        if path.is_file() and path.suffix.lower() == ".pdf":
            yield path
            return
        if path.is_dir():
            for p in sorted(path.rglob("*.pdf")):
                yield p

    def ingest(self, path: str | os.PathLike) -> dict:
        """
        Ingest a PDF file or a folder of PDFs into the persistent Chroma DB.
        Uses deterministic IDs to reduce duplicates across re-ingestions.
        """
        target = Path(path)
        db = self._ensure_db()

        pdfs = list(self._iter_pdfs(target))
        if not pdfs:
            return {"added_chunks": 0, "pdfs": 0}

        total_added = 0
        for pdf in pdfs:
            raw_docs = self._load_pdf(pdf)
            chunks = self.splitter.split_documents(raw_docs)
            for c in chunks:
                c.page_content = _sanitize_text(c.page_content)

            ids: list[str] = []
            for c in chunks:
                src = str(c.metadata.get("source") or str(pdf))
                page = c.metadata.get("page")
                ids.append(_sha1(f"{src}::{page}::{c.page_content}"))

            try:
                db.add_documents(chunks, ids=ids)
                total_added += len(chunks)
            except Exception:
                # If IDs already exist, Chroma will error; fall back to best-effort add.
                # This still keeps the DB usable even if some duplicates slip through.
                db.add_documents(chunks)
                total_added += len(chunks)

        try:
            db.persist()
        except Exception:
            # Newer Chroma versions may no-op persist; ignore.
            pass

        return {"added_chunks": total_added, "pdfs": len(pdfs)}

    def retrieve(self, query: str, *, k: int = 4) -> list[RetrievedChunk]:
        db = self._ensure_db()
        docs = db.similarity_search(query, k=k)
        out: list[RetrievedChunk] = []
        for d in docs:
            md = d.metadata or {}
            out.append(
                RetrievedChunk(
                    content=d.page_content,
                    source=str(md.get("source") or "unknown"),
                    page=md.get("page") if isinstance(md.get("page"), int) else None,
                )
            )
        return out

    def build_prompt(self, query: str, chunks: Sequence[RetrievedChunk], *, style: str = "short") -> str:
        if not chunks:
            return query

        context_lines: list[str] = []
        for i, c in enumerate(chunks, start=1):
            src = Path(c.source).name if c.source else "unknown"
            page = f", p.{c.page}" if c.page is not None else ""
            context_lines.append(f"[{i}] {src}{page}\n{c.content}")

        context = "\n\n".join(context_lines)
        if style == "detailed":
            extra = (
                "Provide a thorough explanation with structure and examples where helpful. "
                "Do not describe your internal step-by-step reasoning; just give a clear explanation.\n\n"
            )
        else:
            extra = "Keep the answer concise and to the point.\n\n"

        return (
            "You are a private AI tutor. Use ONLY the provided context to answer.\n"
            "If the answer is not in the context, say you don't know and suggest what to look for.\n\n"
            + extra
            + f"Context:\n{context}\n\n"
            + f"Question:\n{query}\n"
        )

    def answer(self, query: str, *, k: int = 4, style: str = "short") -> tuple[str, list[RetrievedChunk]]:
        chunks = self.retrieve(query, k=k)
        prompt = self.build_prompt(query, chunks, style=style)
        resp = self.llm.invoke(prompt)
        return resp, chunks

    def stream_answer(self, query: str, *, k: int = 4, style: str = "short"):
        """
        Yields incremental text chunks.
        """
        chunks = self.retrieve(query, k=k)
        prompt = self.build_prompt(query, chunks, style=style)
        for part in self.llm.stream(prompt):
            yield part, chunks

