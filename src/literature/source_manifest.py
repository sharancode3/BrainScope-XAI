"""Allowlisted local corpus manifest for the optional Stage 08 research-paper assistant."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAPERS_DIR = Path(
    os.getenv("BRAINSCOPE_RESEARCH_PAPERS_DIR", r"C:\SHARAN PROJECTS\mini proj\Research Papers")
)
DEFAULT_INDEX_DIR = Path(
    os.getenv("BRAINSCOPE_LIT_INDEX_DIR", str(REPO_ROOT / "results" / "literature_index"))
)

PROJECT_DOC_SPECS = (
    {
        "source_id": "DOC-HANDOFF",
        "title": "BrainScope-XAI Phase 0 to Phase 3 Project Handoff",
        "authors": "BrainScope-XAI Project Audit",
        "year": 2026,
        "doi": "",
        "corpus_group": "Committed Project Handoff Record",
        "rel_path": "docs/project_handoff/PHASE0_TO_PHASE3_PROJECT_HANDOFF.md",
    },
    {
        "source_id": "DOC-TRACE",
        "title": "BrainScope-XAI Claim Traceability Appendix",
        "authors": "BrainScope-XAI Project Audit",
        "year": 2026,
        "doi": "",
        "corpus_group": "Committed Project Handoff Record",
        "rel_path": "docs/project_handoff/CLAIM_TRACEABILITY_APPENDIX.md",
    },
    {
        "source_id": "DOC-LEDGER",
        "title": "BrainScope-XAI Application Phase Claim Ledger",
        "authors": "BrainScope-XAI Application Phase Audit",
        "year": 2026,
        "doi": "",
        "corpus_group": "Committed Application Evidence Audit",
        "rel_path": "docs/project_handoff/application_story/claim_ledger.md",
    },
    {
        "source_id": "DOC-STAGE20",
        "title": "Stage 20 Ensemble Backend Implementation Report",
        "authors": "BrainScope-XAI Continuation Audit",
        "year": 2026,
        "doi": "",
        "corpus_group": "Committed Backend Verification Record",
        "rel_path": "results/continuation/stage20_ensemble_backend_2026-12-07/stage20_implementation_report.md",
    },
)

EXCLUDED_FOLDER_MARKER = "06 - Set Aside"


@dataclass(frozen=True)
class SourceEntry:
    source_id: str
    source_type: str  # "curated_paper" | "project_record"
    title: str
    authors: str
    year: int
    doi: str
    local_rel_path: str
    corpus_group: str
    page_count: int
    sha256: str
    abs_path: str

    def to_public_dict(self) -> dict:
        d = asdict(self)
        d.pop("abs_path", None)
        return d


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_authors_from_formatted_ref(formatted_ref: str) -> str:
    if not formatted_ref:
        return "Unknown"
    # e.g. '[1] Chen, Y., Wang, L., ..., "Title", Journal...'
    no_num = re.sub(r"^\[\d+\]\s*", "", formatted_ref).strip()
    if '"' in no_num:
        return no_num.split('"', 1)[0].strip().rstrip(",")
    return no_num[:120]


def build_allowlisted_manifest(
    papers_dir: Path | None = None,
    repo_root: Path | None = None,
) -> list[SourceEntry]:
    """Assemble metadata strictly for allowlisted project records and the 20 curated PDFs."""
    root = (repo_root or REPO_ROOT).resolve()
    pdir = (papers_dir or DEFAULT_PAPERS_DIR).resolve()
    entries: list[SourceEntry] = []

    for spec in PROJECT_DOC_SPECS:
        fpath = (root / spec["rel_path"]).resolve()
        if not str(fpath).startswith(str(root)) or not fpath.is_file():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        heading_count = sum(1 for ln in lines if ln.startswith("## ")) or 1
        entries.append(
            SourceEntry(
                source_id=spec["source_id"],
                source_type="project_record",
                title=spec["title"],
                authors=spec["authors"],
                year=spec["year"],
                doi=spec["doi"],
                local_rel_path=spec["rel_path"],
                corpus_group=spec["corpus_group"],
                page_count=heading_count,
                sha256=_sha256_file(fpath),
                abs_path=str(fpath),
            )
        )

    f20_path = pdir / "final-20-index.json"
    ppt_path = pdir / "PPT_REFERENCES_FINAL_ORDER.json"
    if f20_path.is_file() and ppt_path.is_file():
        f20_items = json.loads(f20_path.read_text(encoding="utf-8"))
        ppt_items = json.loads(ppt_path.read_text(encoding="utf-8"))
        ppt_by_id = {str(x.get("file_id", "")): x for x in ppt_items}

        for item in f20_items:
            pid = str(item.get("paper_id", "")).strip()
            raw_dest = str(item.get("destination", "")).strip()
            # Map recorded destination cleanly relative to Research Papers root
            rel_path = ""
            if "Research Papers" in raw_dest:
                rel_path = raw_dest.split("Research Papers", 1)[1].lstrip("\\/")
            else:
                rel_path = Path(raw_dest).name
            if EXCLUDED_FOLDER_MARKER.lower() in rel_path.lower():
                continue

            pdf_path = (pdir / rel_path).resolve()
            if not str(pdf_path).startswith(str(pdir)) or not pdf_path.is_file():
                continue

            doc = pymupdf.open(str(pdf_path))
            page_count = len(doc)
            doc.close()

            ppt_meta = ppt_by_id.get(pid, {})
            authors = _extract_authors_from_formatted_ref(str(ppt_meta.get("formatted_reference", "")))
            ref_num = ppt_meta.get("reference")
            sid = pid or f"REF-{ref_num}"

            entries.append(
                SourceEntry(
                    source_id=sid,
                    source_type="curated_paper",
                    title=str(item.get("title") or ppt_meta.get("title") or pdf_path.stem),
                    authors=authors,
                    year=int(item.get("year") or 0),
                    doi=str(item.get("doi") or ppt_meta.get("doi") or ""),
                    local_rel_path=f"Research Papers/{rel_path.replace(chr(92), '/')}",
                    corpus_group=str(item.get("topic_name") or "Curated Research Paper"),
                    page_count=page_count,
                    sha256=_sha256_file(pdf_path),
                    abs_path=str(pdf_path),
                )
            )

    return entries
