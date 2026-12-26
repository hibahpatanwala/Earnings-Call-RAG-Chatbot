"""Earnings-call RAG chatbot: core classes.

Pipeline: load transcripts -> chunk -> embed (Gemini) -> store (ChromaDB)
-> retrieve top-k chunks -> answer with an LLM using only those chunks.
"""
from __future__ import annotations

import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import chromadb
from google import genai
from google.genai import errors, types
from pypdf import PdfReader

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = os.environ.get("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")  # override with an env var if retired


@dataclass
class Chunk:
    text: str
    company: str
    quarter: str
    source: str
    index: int

    @property
    def id(self) -> str:
        return f"{self.source}-{self.index}"


# ---------- Loaders (inheritance + polymorphism) ----------
class BaseLoader(ABC):
    """Abstract loader: each subclass knows how to read one file type."""

    extensions: tuple[str, ...] = ()

    @abstractmethod
    def read(self, path: Path) -> str: ...

    def can_load(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions


class TextLoader(BaseLoader):
    extensions = (".txt", ".md")

    def read(self, path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="ignore")


class PdfLoader(BaseLoader):
    extensions = (".pdf",)

    def read(self, path: Path) -> str:
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)


class TranscriptLoader:
    """Reads every supported file in a folder and splits it into chunks.

    File names follow your repo's convention, e.g.
      INFY_Q2_FY25_transcript.txt -> company=INFY, quarter=Q2_FY25
      Q2_FY25_transcript.txt      -> company=TCS (old TCS files have no prefix)
    """

    def __init__(self, folder: str, chunk_words: int = 250, overlap: int = 50):
        self.folder = Path(folder)
        self.chunk_words = chunk_words
        self.overlap = overlap
        self.loaders: list[BaseLoader] = [TextLoader(), PdfLoader()]

    @staticmethod
    def parse_name(stem: str) -> tuple[str, str]:
        m = re.match(
            r"^(?:(TCS|INFY|WIPRO|HCLTECH)_)?(Q[1-4])_?(FY\d{2})", stem, re.IGNORECASE
        )
        if not m:
            return stem.split("_")[0].upper(), "NA"
        company = (m.group(1) or "TCS").upper()
        return company, f"{m.group(2).upper()}_{m.group(3).upper()}"

    def _loader_for(self, path: Path) -> BaseLoader | None:
        return next((l for l in self.loaders if l.can_load(path)), None)

    def _split(self, text: str) -> list[str]:
        words = re.sub(r"\s+", " ", text).split()
        step = self.chunk_words - self.overlap
        return [
            " ".join(words[i : i + self.chunk_words])
            for i in range(0, max(len(words), 1), step)
            if words[i : i + self.chunk_words]
        ]

    def load(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        for path in sorted(self.folder.iterdir()):
            loader = self._loader_for(path)
            if loader is None:
                continue
            company, quarter = self.parse_name(path.stem)
            for i, piece in enumerate(self._split(loader.read(path))):
                chunks.append(Chunk(piece, company, quarter, path.name, i))
        return chunks


# ---------- Embeddings ----------
TOKENS_PER_MIN = 22_000  # stay under the free-tier limit of 30,000 per minute
BATCH_SIZE = 15


def estimate_tokens(text: str) -> int:
    return len(text) // 3 + 1  # conservative estimate


class Embedder:
    """Embeds text with Gemini, throttled to respect the free-tier token limit."""

    def __init__(self, client: genai.Client):
        self.client = client
        self._log: list[tuple[float, int]] = []  # (time, tokens) in the last minute

    def _wait_for_budget(self, tokens: int) -> None:
        while True:
            now = time.time()
            self._log = [(t, n) for t, n in self._log if now - t < 60]
            used = sum(n for _, n in self._log)
            if not self._log or used + tokens <= TOKENS_PER_MIN:
                break
            time.sleep(max(self._log[0][0] + 60 - now, 0.5) + 0.5)
        self._log.append((time.time(), tokens))

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        self._wait_for_budget(sum(estimate_tokens(t) for t in texts))
        for _ in range(8):
            try:
                resp = self.client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                return [e.values for e in resp.embeddings]
            except errors.ClientError as e:
                if getattr(e, "code", None) != 429:
                    raise
                m = re.search(r"retry in ([\d.]+)s", str(e))
                time.sleep((float(m.group(1)) if m else 20) + 2)
        raise RuntimeError("Still rate-limited after several retries. Wait a few minutes and try again.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


# ---------- Vector database ----------
class VectorStore:
    def __init__(self, path: str = "chroma_db"):
        self.db = chromadb.PersistentClient(path=path)
        self.col = self.db.get_or_create_collection(
            "transcripts", metadata={"hnsw:space": "cosine"}
        )

    def count(self) -> int:
        return self.col.count()

    def existing_ids(self) -> set[str]:
        return set(self.col.get(include=[])["ids"])

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[
                {"company": c.company, "quarter": c.quarter, "source": c.source}
                for c in chunks
            ],
        )

    def search(self, vector: list[float], k: int = 5, company: str | None = None):
        res = self.col.query(
            query_embeddings=[vector],
            n_results=k,
            where={"company": company} if company else None,
        )
        return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


# ---------- The chatbot ----------
SYSTEM_PROMPT = """You are an equity-research assistant.
Answer ONLY from the transcript excerpts provided in the context.
If the excerpts do not contain the answer, say: "The transcripts do not cover this."
Rules:
- Be concise: at most 5 sentences, in plain business English.
- Mention the company and quarter for each claim, e.g. (TCS, Q1FY26).
- Do not use outside knowledge and do not guess numbers."""


class RAGChatbot:
    def __init__(self, api_key: str | None = None, db_path: str = "chroma_db"):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY (environment variable or Streamlit secret).")
        self.client = genai.Client(api_key=key)
        self.embedder = Embedder(self.client)
        self.store = VectorStore(db_path)

    def build_index(self, folder: str, companies: list[str] | None = None, progress=None) -> tuple[int, int]:
        """Embed chunks that are not indexed yet. Safe to stop and re-run: finished batches are kept.

        Returns (newly_indexed, total_chunks_for_selection)."""
        chunks = TranscriptLoader(folder).load()
        if companies:
            chunks = [c for c in chunks if c.company in companies]
        if not chunks:
            raise ValueError(f"No matching .txt/.md/.pdf transcripts found in '{folder}'.")
        done_ids = self.store.existing_ids()
        todo = [c for c in chunks if c.id not in done_ids]
        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i : i + BATCH_SIZE]
            self.store.add(batch, self.embedder.embed_documents([c.text for c in batch]))
            if progress:
                progress(min(i + BATCH_SIZE, len(todo)), len(todo))
        return len(todo), len(chunks)

    def ask(self, question: str, k: int = 5, company: str | None = None):
        hits = self.store.search(self.embedder.embed_query(question), k, company)
        context = "\n\n".join(
            f"[{m['company']} {m['quarter']}] {doc}" for doc, m, _ in hits
        )
        prompt = f"Context:\n{context}\n\nQuestion: {question}"
        resp = self.client.models.generate_content(
            model=CHAT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=0.2
            ),
        )
        return resp.text, hits