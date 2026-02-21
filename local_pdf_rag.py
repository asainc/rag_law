#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Projeto local de RAG para PDFs (fora do Databricks)

Funcionalidades:
- Extração robusta de PDF (PyMuPDF -> pdfplumber -> pypdf)
- OCR opcional (pytesseract + tesseract do sistema)
- Limpeza de texto (hifenização, quebras visuais, normalização)
- Remoção heurística de header/footer repetido
- Chunking sem cortar palavras/frases
- Embeddings locais (sentence-transformers)
- Base vetorial local persistente (ChromaDB)
- RAG com LLM gratuita (Groq) ou local (Ollama)

Uso:
  python local_pdf_rag.py ingest
  python local_pdf_rag.py ask --q "Qual foi a decisão final?"
  python local_pdf_rag.py debug --file "meu_arquivo.pdf"
"""

from __future__ import annotations

import os
import re
import io
import json
import sys
import time
import hashlib
import argparse
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import Counter

import requests
from tqdm import tqdm
from dotenv import load_dotenv

# PDF parsers
import fitz  # PyMuPDF
import pdfplumber
from pypdf import PdfReader

# OCR opcional
try:
    import pytesseract
    from PIL import Image
except Exception:
    pytesseract = None
    Image = None

# Embeddings + Vector DB
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings as ChromaSettings

# LLM compatível OpenAI (para Groq)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# ============================================================
# Config / Settings
# ============================================================

load_dotenv()


@dataclass
class AppConfig:
    # Paths
    pdf_dir: str = os.getenv("PDF_DIR", "./data/pdfs")
    chroma_dir: str = os.getenv("CHROMA_DIR", "./data/chroma")
    collection_name: str = os.getenv("COLLECTION_NAME", "pdf_chunks")
    ingest_log_file: str = "./data/logs/ingest_report.jsonl"

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "250"))  # overlap semântico (não corte de chars)
    min_chunk_len: int = int(os.getenv("MIN_CHUNK_LEN", "80"))

    # OCR
    ocr_enabled: bool = os.getenv("OCR_ENABLED", "false").lower() == "true"
    ocr_lang: str = os.getenv("OCR_LANG", "por")

    # Embeddings
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    # LLM provider
    llm_provider: str = os.getenv("LLM_PROVIDER", "none").lower()  # groq | ollama | none

    # Groq
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Ollama
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1:8b")


CFG = AppConfig()


# ============================================================
# Modelos internos
# ============================================================

@dataclass
class PageText:
    page_number: int
    text: str


@dataclass
class ExtractMeta:
    extractor: Optional[str]
    fallbacks_tried: List[str]
    scanned_like: bool
    ocr_used: bool
    total_chars: int
    page_count_with_text: int
    error: Optional[str]


# ============================================================
# Utilidades gerais
# ============================================================

def ensure_dirs():
    Path(CFG.pdf_dir).mkdir(parents=True, exist_ok=True)
    Path(CFG.chroma_dir).mkdir(parents=True, exist_ok=True)
    Path(CFG.ingest_log_file).parent.mkdir(parents=True, exist_ok=True)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def has_tesseract() -> bool:
    """Verifica se o binário tesseract está disponível no sistema."""
    import shutil
    return shutil.which("tesseract") is not None


# ============================================================
# Normalização de texto (robusta)
# ============================================================

def normalize_text(text: str) -> str:
    """
    Normaliza texto extraído de PDF sem destruir parágrafos:
    - corrige hifenização (funda-\\nmentação -> fundamentação)
    - preserva parágrafos
    - junta quebras de linha visuais
    - remove caracteres de controle
    """
    if not text:
        return ""

    # Unicode consistente
    text = unicodedata.normalize("NFKC", text)

    # Normaliza quebras de linha
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove controles (mantendo \n e \t)
    text = "".join(ch if (ch in "\n\t" or ord(ch) >= 32) else " " for ch in text)

    # Corrige hifenização em quebra de linha: "exem-\nplo" -> "exemplo"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # Preserva parágrafos (2+ quebras)
    text = re.sub(r"\n\s*\n+", "<<<PARA>>>", text)

    # Quebra visual (1 linha) vira espaço
    text = re.sub(r"\s*\n\s*", " ", text)

    # Restaura parágrafos
    text = text.replace("<<<PARA>>>", "\n\n")

    # Remove espaços excessivos
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n\n *", "\n\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# Extração robusta de PDF (fall-backs)
# ============================================================

def extract_with_pymupdf(pdf_bytes: bytes) -> List[PageText]:
    """
    Extração robusta com PyMuPDF reconstruindo por palavras (evita cortes/ordem ruim).
    """
    pages: List[PageText] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            words = page.get_text("words") or []
            if not words:
                continue

            # words = [x0, y0, x1, y1, "word", block_no, line_no, word_no]
            words = sorted(words, key=lambda w: (round(w[1], 1), round(w[0], 1)))

            lines: List[str] = []
            current_line: List[Tuple[float, str]] = []
            current_y = None
            y_tol = 3.0  # tolerância vertical para "mesma linha"

            for w in words:
                x0, y0, x1, y1, token = w[:5]
                token = str(token).strip()
                if not token:
                    continue

                if current_y is None:
                    current_y = y0
                    current_line = [(x0, token)]
                    continue

                if abs(y0 - current_y) <= y_tol:
                    current_line.append((x0, token))
                else:
                    # fecha linha anterior
                    current_line = sorted(current_line, key=lambda t: t[0])
                    line_text = " ".join(tok for _, tok in current_line).strip()
                    if line_text:
                        lines.append(line_text)

                    current_y = y0
                    current_line = [(x0, token)]

            # fecha última linha
            if current_line:
                current_line = sorted(current_line, key=lambda t: t[0])
                line_text = " ".join(tok for _, tok in current_line).strip()
                if line_text:
                    lines.append(line_text)

            txt = normalize_text("\n".join(lines))
            if txt:
                pages.append(PageText(page_number=i + 1, text=txt))
    finally:
        doc.close()

    return pages


def extract_with_pdfplumber(pdf_bytes: bytes) -> List[PageText]:
    """
    Fallback com pdfplumber (bom para muitos PDFs de layout diferente).
    """
    pages: List[PageText] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            txt = page.extract_text() or ""
            txt = normalize_text(txt)
            if txt:
                pages.append(PageText(page_number=i, text=txt))
    return pages


def extract_with_pypdf(pdf_bytes: bytes) -> List[PageText]:
    """
    Fallback simples com pypdf.
    """
    pages: List[PageText] = []
    reader = PdfReader(io.BytesIO(pdf_bytes))
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        txt = normalize_text(txt)
        if txt:
            pages.append(PageText(page_number=i, text=txt))
    return pages


def ocr_with_pymupdf(pdf_bytes: bytes, lang: str = "por") -> List[PageText]:
    """
    OCR por página usando PyMuPDF (render em imagem) + pytesseract.
    Requer:
      - pytesseract instalado
      - tesseract instalado no SO
    """
    if pytesseract is None or Image is None:
        raise RuntimeError("pytesseract/Pillow não disponíveis.")
    if not has_tesseract():
        raise RuntimeError("Tesseract (binário) não encontrado no sistema.")

    pages: List[PageText] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)

            # Aumenta resolução para OCR (melhor acurácia)
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            txt = pytesseract.image_to_string(img, lang=lang) or ""
            txt = normalize_text(txt)
            if txt:
                pages.append(PageText(page_number=i + 1, text=txt))
    finally:
        doc.close()

    return pages


def strip_repeated_headers_footers(pages: List[PageText], min_repeat_ratio: float = 0.6) -> List[PageText]:
    """
    Remove header/footer repetidos por heurística simples:
    - pega primeira e última linha de cada página
    - se repetir em >= 60% das páginas, remove
    """
    if not pages:
        return pages

    top_lines = []
    bottom_lines = []

    for p in pages:
        lines = [ln.strip() for ln in p.text.split("\n") if ln.strip()]
        if not lines:
            continue
        top_lines.append(lines[0])
        bottom_lines.append(lines[-1])

    total_pages = len(pages)
    if total_pages == 0:
        return pages

    top_counter = Counter(top_lines)
    bottom_counter = Counter(bottom_lines)

    repeated_tops = {
        line for line, c in top_counter.items()
        if len(line) > 5 and (c / total_pages) >= min_repeat_ratio
    }
    repeated_bottoms = {
        line for line, c in bottom_counter.items()
        if len(line) > 5 and (c / total_pages) >= min_repeat_ratio
    }

    cleaned_pages: List[PageText] = []
    for p in pages:
        lines = p.text.split("\n")
        stripped = [ln.strip() for ln in lines if ln.strip()]

        if not stripped:
            cleaned_pages.append(p)
            continue

        # Remove topo repetido (primeira ocorrência)
        if stripped and stripped[0] in repeated_tops:
            target = stripped[0]
            removed = False
            new_lines = []
            for ln in lines:
                if not removed and ln.strip() == target:
                    removed = True
                    continue
                new_lines.append(ln)
            lines = new_lines

        # Remove rodapé repetido (última ocorrência)
        stripped2 = [ln.strip() for ln in lines if ln.strip()]
        if stripped2 and stripped2[-1] in repeated_bottoms:
            target = stripped2[-1]
            idxs = [i for i, ln in enumerate(lines) if ln.strip() == target]
            if idxs:
                del lines[idxs[-1]]

        txt = normalize_text("\n".join(lines))
        cleaned_pages.append(PageText(page_number=p.page_number, text=txt))

    return cleaned_pages


def extract_pdf_text_robust(pdf_bytes: bytes, cfg: AppConfig) -> Tuple[List[PageText], ExtractMeta]:
    """
    Estratégia de extração:
    1) PyMuPDF
    2) pdfplumber
    3) pypdf
    4) OCR opcional (se parecer escaneado)

    Escolha principal por "texto suficiente"; em caso de pouco texto, tenta fallback.
    """
    extractors = [
        ("pymupdf", extract_with_pymupdf),
        ("pdfplumber", extract_with_pdfplumber),
        ("pypdf", extract_with_pypdf),
    ]

    pages: List[PageText] = []
    meta = ExtractMeta(
        extractor=None,
        fallbacks_tried=[],
        scanned_like=False,
        ocr_used=False,
        total_chars=0,
        page_count_with_text=0,
        error=None,
    )

    def summarize(pgs: List[PageText]) -> Tuple[int, int]:
        return sum(len(p.text) for p in pgs), len([p for p in pgs if p.text.strip()])

    # Tenta extratores clássicos
    for name, fn in extractors:
        meta.fallbacks_tried.append(name)
        try:
            candidate = fn(pdf_bytes)
            candidate = strip_repeated_headers_footers(candidate, min_repeat_ratio=0.6)

            total_chars, page_count = summarize(candidate)

            # Atualiza meta
            meta.extractor = name
            meta.total_chars = total_chars
            meta.page_count_with_text = page_count

            # Se conseguiu algo razoável, usa
            pages = candidate
            avg_chars_per_page = total_chars / max(1, page_count)
            if total_chars >= 800 and avg_chars_per_page >= 80:
                break

        except Exception as e:
            meta.error = f"{name} failed: {repr(e)}"

    # Heurística: PDF parece escaneado (muito pouco texto)
    avg_chars = meta.total_chars / max(1, meta.page_count_with_text)
    if meta.total_chars < 800 or avg_chars < 80:
        meta.scanned_like = True

    # OCR opcional
    if cfg.ocr_enabled and meta.scanned_like:
        try:
            ocr_pages = ocr_with_pymupdf(pdf_bytes, lang=cfg.ocr_lang)
            ocr_pages = strip_repeated_headers_footers(ocr_pages, min_repeat_ratio=0.6)
            ocr_total, ocr_count = summarize(ocr_pages)

            if ocr_total > meta.total_chars:
                pages = ocr_pages
                meta.extractor = "ocr(pymupdf+tesseract)"
                meta.ocr_used = True
                meta.total_chars = ocr_total
                meta.page_count_with_text = ocr_count
        except Exception as e:
            suffix = f" | OCR failed: {repr(e)}"
            meta.error = (meta.error or "") + suffix

    return pages, meta


# ============================================================
# Chunking sem cortar palavras/frases
# ============================================================

def _split_sentences(text: str) -> List[str]:
    """
    Split heurístico por sentenças (PT/geral).
    """
    text = text.strip()
    if not text:
        return []
    parts = re.split(r'(?<=[\.\!\?\;])\s+', text)
    return [p.strip() for p in parts if p.strip()]


def _split_by_words_no_cut(text: str, max_len: int) -> List[str]:
    """
    Fallback: divide por palavras sem cortar no meio.
    """
    words = text.split()
    if not words:
        return []

    out = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        if len(cand) <= max_len:
            cur = cand
        else:
            out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def chunk_text(text: str, chunk_size: int, overlap: int = 0, min_chunk_len: int = 80) -> List[str]:
    """
    Chunking semântico e "seguro":
    - preserva parágrafos quando possível
    - quebra parágrafos longos em sentenças
    - se necessário, quebra por palavras (sem cortar)
    - overlap semântico (1 unidade), não overlap por caractere
    """
    text = normalize_text(text)
    if not text:
        return []

    if chunk_size < 200:
        raise ValueError("chunk_size muito pequeno; use >= 200.")

    # overlap é usado como "sinal" para ativar repetição da última unidade
    # (evita corte no meio da palavra)
    unit_overlap = 1 if overlap > 0 else 0

    # Se o texto não tiver parágrafos, vira um único parágrafo
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    # 1) transforma em unidades (parágrafo > sentença > palavras)
    units: List[str] = []
    for p in paragraphs:
        if len(p) <= chunk_size:
            units.append(p)
            continue

        sents = _split_sentences(p)
        if not sents:
            sents = [p]

        for s in sents:
            if len(s) <= chunk_size:
                units.append(s)
            else:
                units.extend(_split_by_words_no_cut(s, chunk_size))

    # 2) monta chunks
    chunks: List[str] = []
    current_units: List[str] = []

    def units_to_text(lst: List[str]) -> str:
        # Usa espaço para juntar unidades; parágrafos já foram preservados como unidade
        return " ".join(x.strip() for x in lst if x and x.strip()).strip()

    for u in units:
        candidate_units = current_units + [u]
        candidate_text = units_to_text(candidate_units)

        if len(candidate_text) <= chunk_size:
            current_units = candidate_units
            continue

        # fecha chunk atual
        if current_units:
            chunks.append(units_to_text(current_units))

        # overlap semântico: repete última unidade inteira (sem cortar)
        tail_units = current_units[-unit_overlap:] if (current_units and unit_overlap > 0) else []

        trial_units = tail_units + [u]
        trial_text = units_to_text(trial_units)

        if len(trial_text) <= chunk_size:
            current_units = trial_units
        else:
            # ainda não coube: quebra u por palavras sem corte
            pieces = _split_by_words_no_cut(u, chunk_size)
            if not pieces:
                current_units = []
                continue

            if tail_units:
                # tenta encaixar primeiro pedaço com overlap
                first = units_to_text(tail_units + [pieces[0]])
                if len(first) <= chunk_size:
                    current_units = [first]
                    for extra in pieces[1:]:
                        chunks.append(units_to_text(current_units))
                        current_units = [extra]
                else:
                    # se nem com overlap couber, descarta overlap
                    current_units = [pieces[0]]
                    for extra in pieces[1:]:
                        chunks.append(units_to_text(current_units))
                        current_units = [extra]
            else:
                current_units = [pieces[0]]
                for extra in pieces[1:]:
                    chunks.append(units_to_text(current_units))
                    current_units = [extra]

    if current_units:
        chunks.append(units_to_text(current_units))

    # 3) limpeza final
    final_chunks: List[str] = []
    for ch in chunks:
        ch = normalize_text(ch)
        if len(ch) >= min_chunk_len:
            final_chunks.append(ch)

    return final_chunks


# ============================================================
# Embeddings + ChromaDB (persistente local)
# ============================================================

class LocalVectorStore:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg

        # Chroma persistente em disco
        self.client = chromadb.PersistentClient(
            path=cfg.chroma_dir,
            settings=ChromaSettings(anonymized_telemetry=False)
        )

        self.collection = self.client.get_or_create_collection(
            name=cfg.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        # Modelo de embeddings local (multilíngue)
        self.embedder = SentenceTransformer(cfg.embedding_model)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True
        ).tolist()

    def upsert_chunks(self, chunks: List[Dict], batch_size: int = 128):
        """
        chunks = [{id, text, metadata...}, ...]
        """
        if not chunks:
            return

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            ids = [c["id"] for c in batch]
            docs = [c["text"] for c in batch]
            metas = [c["metadata"] for c in batch]
            embs = self.embed_texts(docs)

            # upsert evita erro se já existir
            self.collection.upsert(
                ids=ids,
                documents=docs,
                metadatas=metas,
                embeddings=embs,
            )

    def query(self, query_text: str, k: int = 5, where: Optional[dict] = None) -> List[Dict]:
        q_emb = self.embed_texts([query_text])[0]
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            where=where
        )

        # Padroniza saída
        out = []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        mets = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        for _id, doc, meta, dist in zip(ids, docs, mets, dists):
            item = {"id": _id, "text": doc, "distance": dist}
            if isinstance(meta, dict):
                item.update(meta)
            out.append(item)
        return out


# ============================================================
# Ingestão local (PDF -> chunks -> Chroma)
# ============================================================

def make_chunk_id(file_path: str, page_number: int, chunk_id: int, text: str) -> str:
    raw = f"{file_path}||{page_number}||{chunk_id}||{text}"
    return sha256_text(raw)


def build_chunks_from_pages(file_path: str, pages: List[PageText], cfg: AppConfig) -> List[Dict]:
    chunks: List[Dict] = []
    file_name = Path(file_path).name
    doc_id = sha256_text(str(Path(file_path).resolve()))

    for p in pages:
        page_chunks = chunk_text(
            p.text,
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
            min_chunk_len=cfg.min_chunk_len
        )

        for idx, ch in enumerate(page_chunks):
            chunk_uid = make_chunk_id(file_path, p.page_number, idx, ch)
            chunks.append({
                "id": chunk_uid,
                "text": ch,
                "metadata": {
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "path": str(Path(file_path).resolve()),
                    "page_number": p.page_number,
                    "chunk_id": idx,
                    "ingested_at": now_ts(),
                }
            })
    return chunks


def list_pdf_files(pdf_dir: str) -> List[str]:
    p = Path(pdf_dir)
    if not p.exists():
        return []
    return [str(x) for x in p.rglob("*.pdf") if x.is_file()]


def append_ingest_log(record: Dict, log_file: str):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def ingest_pdfs(cfg: AppConfig):
    ensure_dirs()
    files = list_pdf_files(cfg.pdf_dir)
    if not files:
        print(f"Nenhum PDF encontrado em: {cfg.pdf_dir}")
        return

    store = LocalVectorStore(cfg)

    print(f"PDFs encontrados: {len(files)}")
    total_chunks = 0

    for file_path in tqdm(files, desc="Ingerindo PDFs"):
        rec = {
            "timestamp": now_ts(),
            "file_path": str(Path(file_path).resolve()),
            "file_name": Path(file_path).name,
            "status": "ok",
        }

        try:
            with open(file_path, "rb") as f:
                pdf_bytes = f.read()

            rec["file_sha256"] = sha256_bytes(pdf_bytes)
            rec["file_size_bytes"] = len(pdf_bytes)

            pages, meta = extract_pdf_text_robust(pdf_bytes, cfg)
            rec["extract_meta"] = asdict(meta)

            chunks = build_chunks_from_pages(file_path, pages, cfg)
            rec["n_pages_with_text"] = len(pages)
            rec["n_chunks"] = len(chunks)

            # Upsert no Chroma
            store.upsert_chunks(chunks)
            total_chunks += len(chunks)

            # Amostras de debug rápidas
            rec["sample_preview"] = (chunks[0]["text"][:300] if chunks else "")

        except Exception as e:
            rec["status"] = "error"
            rec["error"] = repr(e)

        append_ingest_log(rec, cfg.ingest_log_file)

    print("\n✅ Ingestão concluída.")
    print(f"Total de chunks processados (rodada atual): {total_chunks}")
    print(f"Base vetorial: {cfg.chroma_dir} | coleção: {cfg.collection_name}")
    print(f"Log: {cfg.ingest_log_file}")


# ============================================================
# LLMs (Groq / Ollama / none)
# ============================================================

class LLMClient:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.provider = cfg.llm_provider

        self._groq = None
        if self.provider == "groq":
            if OpenAI is None:
                raise RuntimeError("Pacote 'openai' não instalado. Rode: pip install openai")
            if not cfg.groq_api_key:
                raise RuntimeError("GROQ_API_KEY ausente no .env")
            self._groq = OpenAI(
                api_key=cfg.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
            )

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1, max_tokens: int = 900) -> str:
        if self.provider == "none":
            return "[LLM desabilitada]"

        if self.provider == "groq":
            resp = self._groq.chat.completions.create(
                model=self.cfg.groq_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""

        if self.provider == "ollama":
            url = f"{self.cfg.ollama_base_url.rstrip('/')}/api/chat"
            payload = {
                "model": self.cfg.ollama_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": temperature
                }
            }
            r = requests.post(url, json=payload, timeout=120)
            r.raise_for_status()
            data = r.json()
            return ((data.get("message") or {}).get("content") or "").strip()

        raise ValueError(f"Provider não suportado: {self.provider}")


# ============================================================
# RAG (retrieval + geração)
# ============================================================

def build_context(hits: List[Dict], max_chars: int = 10000) -> str:
    """
    Monta contexto com fontes e trechos recuperados.
    """
    parts = []
    total = 0
    for i, h in enumerate(hits, start=1):
        trecho = (h.get("text") or "").strip()
        if not trecho:
            continue

        header = (
            f"[Fonte {i}] arquivo={h.get('file_name')} | "
            f"página={h.get('page_number')} | chunk={h.get('chunk_id')} | "
            f"distância={round(float(h.get('distance', 0.0)), 4)}\n"
        )
        block = header + trecho + "\n\n"

        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "".join(parts).strip()


def retrieve_only(question: str, k: int = 6, file_filter: Optional[str] = None) -> List[Dict]:
    store = LocalVectorStore(CFG)
    where = None
    if file_filter:
        where = {"file_name": file_filter}
    hits = store.query(question, k=k, where=where)
    return hits


def rag_answer(question: str, k: int = 8, file_filter: Optional[str] = None) -> Dict:
    hits = retrieve_only(question, k=k, file_filter=file_filter)
    context = build_context(hits)

    if CFG.llm_provider == "none":
        return {
            "question": question,
            "answer": "LLM desabilitada. Veja os trechos recuperados em 'hits'.",
            "hits": hits,
            "sources": [
                {
                    "file_name": h.get("file_name"),
                    "page_number": h.get("page_number"),
                    "chunk_id": h.get("chunk_id"),
                    "path": h.get("path"),
                } for h in hits
            ]
        }

    llm = LLMClient(CFG)

    system_prompt = (
        "Você é um assistente para perguntas sobre documentos PDF. "
        "Responda de forma objetiva, precisa e sem inventar informações."
    )

    user_prompt = f"""
Use SOMENTE o contexto abaixo para responder.
Se não houver evidência suficiente, diga explicitamente que não encontrou no material.
Sempre cite fontes como [arquivo, página].

Pergunta:
{question}

Contexto recuperado:
{context}
""".strip()

    answer = llm.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=900
    )

    return {
        "question": question,
        "answer": answer,
        "hits": hits,
        "sources": [
            {
                "file_name": h.get("file_name"),
                "page_number": h.get("page_number"),
                "chunk_id": h.get("chunk_id"),
                "path": h.get("path"),
            } for h in hits
        ]
    }


# ============================================================
# Debug local (ajuda a inspecionar extração/chunking)
# ============================================================

def debug_single_pdf(file_name: str):
    """
    Mostra amostras de extração e chunking para um PDF específico.
    """
    file_path = Path(CFG.pdf_dir) / file_name
    if not file_path.exists():
        print(f"Arquivo não encontrado: {file_path}")
        return

    with open(file_path, "rb") as f:
        pdf_bytes = f.read()

    pages, meta = extract_pdf_text_robust(pdf_bytes, CFG)
    print("=== META EXTRAÇÃO ===")
    print(json.dumps(asdict(meta), ensure_ascii=False, indent=2))

    if not pages:
        print("Nenhuma página com texto extraído.")
        return

    print("\n=== AMOSTRA TEXTO EXTRAÍDO (página 1) ===")
    print(pages[0].text[:2000])

    chunks = build_chunks_from_pages(str(file_path), pages[:2], CFG)  # só 2 páginas para debug
    print(f"\n=== CHUNKS GERADOS (2 primeiras páginas) | total={len(chunks)} ===")
    for i, c in enumerate(chunks[:5], start=1):
        md = c["metadata"]
        print(f"\n--- Chunk {i} | pág={md['page_number']} | chunk_id={md['chunk_id']} ---")
        print(c["text"][:1200])


# ============================================================
# CLI
# ============================================================

def cmd_ingest(_args):
    ingest_pdfs(CFG)


def cmd_ask(args):
    out = rag_answer(
        question=args.q,
        k=args.k,
        file_filter=args.file
    )

    print("\n" + "=" * 100)
    print("PERGUNTA:")
    print(out["question"])
    print("\nRESPOSTA:")
    print(out["answer"])

    print("\nFONTES RECUPERADAS:")
    for s in out["sources"]:
        print(
            f"- {s.get('file_name')} | pág {s.get('page_number')} | "
            f"chunk {s.get('chunk_id')}"
        )

    if args.show_hits:
        print("\nTRECHOS RECUPERADOS:")
        for i, h in enumerate(out["hits"], start=1):
            print("\n" + "-" * 100)
            print(
                f"Top {i} | {h.get('file_name')} | pág {h.get('page_number')} "
                f"| chunk {h.get('chunk_id')} | dist={h.get('distance')}"
            )
            print((h.get("text") or "")[:1200])


def cmd_retrieve(args):
    hits = retrieve_only(args.q, k=args.k, file_filter=args.file)
    print("\n" + "=" * 100)
    print(f"QUERY: {args.q}")
    for i, h in enumerate(hits, start=1):
        print("\n" + "-" * 100)
        print(
            f"Top {i} | {h.get('file_name')} | pág {h.get('page_number')} "
            f"| chunk {h.get('chunk_id')} | dist={h.get('distance')}"
        )
        print((h.get("text") or "")[:1200])


def cmd_debug(args):
    debug_single_pdf(args.file)


def build_parser():
    parser = argparse.ArgumentParser(description="PDF RAG Local (sem Databricks)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ler PDFs e atualizar base vetorial local")
    p_ing.set_defaults(func=cmd_ingest)

    p_ret = sub.add_parser("retrieve", help="Testar retrieval sem LLM")
    p_ret.add_argument("--q", required=True, help="Pergunta/query")
    p_ret.add_argument("-k", type=int, default=5, help="Top-k")
    p_ret.add_argument("--file", default=None, help="Filtrar por file_name (opcional)")
    p_ret.set_defaults(func=cmd_retrieve)

    p_ask = sub.add_parser("ask", help="Perguntar via RAG")
    p_ask.add_argument("--q", required=True, help="Pergunta")
    p_ask.add_argument("-k", type=int, default=8, help="Top-k retrieval")
    p_ask.add_argument("--file", default=None, help="Filtrar por file_name (opcional)")
    p_ask.add_argument("--show-hits", action="store_true", help="Mostrar trechos recuperados")
    p_ask.set_defaults(func=cmd_ask)

    p_dbg = sub.add_parser("debug", help="Debug de extração/chunking para 1 PDF")
    p_dbg.add_argument("--file", required=True, help="Nome do arquivo PDF dentro de data/pdfs")
    p_dbg.set_defaults(func=cmd_debug)

    return parser


def main():
    ensure_dirs()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()