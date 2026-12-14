"""Offline deterministic index builder for the Stage 08 research-paper assistant."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pymupdf

from src.literature.source_manifest import (
    DEFAULT_INDEX_DIR,
    DEFAULT_PAPERS_DIR,
    REPO_ROOT,
    SourceEntry,
    build_allowlisted_manifest,
)

EMBED_MODEL = "nomic-embed-text:latest"
CHAT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def get_loopback_ollama_url() -> str:
    """Return configured Ollama URL only after verifying it points strictly to loopback."""
    raw = os.getenv("BRAINSCOPE_OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme != "http" or (parsed.hostname or "").lower() not in ALLOWED_LOOPBACK_HOSTS:
        raise RuntimeError(
            f"External Ollama URL rejected ({raw}); only local loopback hosts (127.0.0.1 / localhost) are permitted."
        )
    return raw


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ollama_json_request(path: str, payload: dict | None = None, timeout: int = 60) -> dict:
    """Perform a strictly local loopback HTTP JSON call bypassing system proxies."""
    base = get_loopback_ollama_url()
    url = f"{base}{path}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    with _no_proxy_opener().open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def embed_texts_local(texts: list[str], model: str = EMBED_MODEL) -> np.ndarray:
    """Compute L2-normalized float32 embeddings using local Ollama only."""
    if not texts:
        return np.zeros((0, 768), dtype=np.float32)

    vectors: list[list[float]] = []
    batch_size = 24
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        try:
            res = ollama_json_request("/api/embed", {"model": model, "input": batch}, timeout=60)
            embs = res.get("embeddings")
            if isinstance(embs, list) and len(embs) == len(batch):
                vectors.extend(embs)
                continue
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
        # Compatibility fallback to /api/embeddings
        for item in batch:
            res_single = ollama_json_request("/api/embeddings", {"model": model, "prompt": item}, timeout=60)
            vectors.append(res_single["embedding"])

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _split_with_overlap(text: str, max_chars: int = 1100, overlap: int = 160) -> list[str]:
    clean = re.sub(r"[ \t]+", " ", text).strip()
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    parts: list[str] = []
    idx = 0
    step = max(200, max_chars - overlap)
    while idx < len(clean):
        end = min(len(clean), idx + max_chars)
        if end < len(clean):
            ws = clean.rfind(" ", idx + step // 2, end)
            if ws > idx:
                end = ws
        piece = clean[idx:end].strip()
        if piece:
            parts.append(piece)
        if end >= len(clean):
            break
        idx = max(idx + 1, end - overlap)
    return parts


def extract_chunks_for_source(entry: SourceEntry) -> tuple[list[dict], list[int]]:
    """Extract provenance-tagged text chunks from one verified source; return (chunks, unextractable_pages)."""
    chunks: list[dict] = []
    unextractable_pages: list[int] = []
    fpath = Path(entry.abs_path)

    if entry.source_type == "curated_paper":
        doc = pymupdf.open(str(fpath))
        try:
            for p_idx in range(len(doc)):
                page_num = p_idx + 1
                raw_text = doc[p_idx].get_text("text", sort=True) or ""
                if not raw_text.strip():
                    unextractable_pages.append(page_num)
                    continue
                for sub_idx, piece in enumerate(_split_with_overlap(raw_text, max_chars=2200, overlap=250)):
                    chunks.append(
                        {
                            "chunk_id": f"{entry.source_id}_p{page_num}_c{sub_idx}",
                            "source_id": entry.source_id,
                            "source_type": entry.source_type,
                            "title": entry.title,
                            "doi": entry.doi,
                            "local_rel_path": entry.local_rel_path,
                            "locator": f"Page {page_num}",
                            "page_num": page_num,
                            "extraction_method": "pymupdf",
                            "text": piece,
                        }
                    )
        finally:
            doc.close()
    else:
        raw_md = fpath.read_text(encoding="utf-8", errors="replace")
        current_section = "Document Overview"
        buffer: list[str] = []
        sections: list[tuple[str, str]] = []
        for line in raw_md.splitlines():
            if line.startswith("## ") or line.startswith("### "):
                if buffer:
                    sections.append((current_section, "\n".join(buffer)))
                    buffer = []
                current_section = line.lstrip("#").strip()
            else:
                buffer.append(line)
        if buffer:
            sections.append((current_section, "\n".join(buffer)))

        for sec_idx, (sec_title, sec_body) in enumerate(sections):
            for sub_idx, piece in enumerate(_split_with_overlap(sec_body, max_chars=2200, overlap=240)):
                chunks.append(
                    {
                        "chunk_id": f"{entry.source_id}_s{sec_idx}_c{sub_idx}",
                        "source_id": entry.source_id,
                        "source_type": entry.source_type,
                        "title": entry.title,
                        "doi": entry.doi,
                        "local_rel_path": entry.local_rel_path,
                        "locator": f"Section: {sec_title}",
                        "page_num": None,
                        "extraction_method": "markdown_utf8",
                        "text": piece,
                    }
                )

    return chunks, unextractable_pages


def build_offline_index(
    papers_dir: Path | None = None,
    repo_root: Path | None = None,
    index_dir: Path | None = None,
) -> dict:
    """Build and persist the offline literature vector index inside a gitignored directory."""
    target_dir = (index_dir or DEFAULT_INDEX_DIR).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    sources = build_allowlisted_manifest(papers_dir=papers_dir or DEFAULT_PAPERS_DIR, repo_root=repo_root or REPO_ROOT)
    all_chunks: list[dict] = []
    unavailable_pages: dict[str, list[int]] = {}

    for src in sources:
        src_chunks, bad_pages = extract_chunks_for_source(src)
        all_chunks.extend(src_chunks)
        if bad_pages:
            unavailable_pages[src.source_id] = bad_pages

    texts_for_embed = [
        f"Source: {c['source_id']} | {c['title']} | {c['locator']}\n{c['text']}" for c in all_chunks
    ]
    embeddings = embed_texts_local(texts_for_embed, model=EMBED_MODEL)

    manifest_payload = {
        "schema_version": 1,
        "built_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "embed_model": EMBED_MODEL,
        "chat_model": CHAT_MODEL,
        "chunk_count": len(all_chunks),
        "source_count": len(sources),
        "unavailable_pages": unavailable_pages,
        "sources": [s.to_public_dict() for s in sources],
    }

    (target_dir / "manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    (target_dir / "chunks.json").write_text(json.dumps(all_chunks), encoding="utf-8")
    np.save(str(target_dir / "embeddings.npy"), embeddings)
    return manifest_payload
