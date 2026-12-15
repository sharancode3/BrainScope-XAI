# Stage 08 — Local Research Literature Assistant Prerequisites & Boundaries

**Inspection Date:** `2026-12-14`  
**Isolated Branch / Worktree:** `C:\SHARAN PROJECTS\BRAINSCOPE-XAI-app` (`phase3-storytelling-ui` at `ae476db955202909c7187be458c9f71bb38cef3e`)

---

## 1. Local Prerequisite Inventory (Verified Directly)

| Component | Observed Local Status | Evidence / Exact Details |
|---|---|---|
| **Curated PDF Corpus** | **Present & Extractable (`20 / 20` primary PDFs)** | Path `C:\SHARAN PROJECTS\mini proj\Research Papers`; `final-20-index.json` (`20` entries) and `PPT_REFERENCES_FINAL_ORDER.json` (`20` entries). All `337` pages across all `20` PDFs extracted with non-empty text via `pymupdf` (`0` empty/unreadable pages). *(Excluded `06 - Set Aside - Outside Listed Publishers`: `P02`, `P08`, `P09`, `O01`.)* |
| **Project Handoff Records** | **Present in Repo (`4` committed Markdown docs)** | `docs/project_handoff/PHASE0_TO_PHASE3_PROJECT_HANDOFF.md`, `docs/project_handoff/CLAIM_TRACEABILITY_APPENDIX.md`, `docs/project_handoff/application_story/claim_ledger.md`, `results/continuation/stage20_ensemble_backend_2026-12-07/stage20_implementation_report.md`. |
| **Local LLM / Embedding Runtime** | **Ollama `0.40.2` Installed & Tested Offline on Loopback** | `C:\Users\tms10\AppData\Local\Programs\Ollama\ollama.exe`. Not started automatically by OS; when `ollama serve` listens on `127.0.0.1:11434`, offline HTTP calls bypassing proxy (`urllib.request.ProxyHandler({})`) succeed with zero external API keys or downloads. Fails closed (`URLError`) when daemon is stopped. |
| **Approved Local Models on Disk** | **`nomic-embed-text:latest` + `qwen3:4b-instruct-2507-q4_K_M`** | `nomic-embed-text:latest` (`274 MB`, `137M` params, `768`-dim, `2048` ctx, measured `1.73s` cold embed); `qwen3:4b-instruct-2507-q4_K_M` (`2.5 GB`, measured `7.45s` short generation). |
| **Hardware & Memory** | **Sufficient (`23.34 GiB` RAM, `4096 MiB` GPU VRAM)** | `NVIDIA GeForce RTX 3050 Laptop GPU` (`3574 MiB` used / `389 MiB` free during `qwen3:4b` test load). Context capped (`num_ctx=3072`, `num_predict=380`) to avoid memory pressure. |
| **Python Stack** | **Installed (0 new dependencies needed)** | `pymupdf`, `pypdf`, `numpy`, `fastapi`, `httpx`, `sklearn`, plus stdlib `urllib.request`, `json`, `re`, `pathlib`. No `pip install` needed. |
| **Generated Index Location** | **Gitignored Directory (`results/app_runs/literature_index/`)** | Excluded from Git via `.gitignore` (`results/app_runs/*`). PDFs and index binaries are never committed to Git. Clean clones without `Research Papers/` or without a running local Ollama service automatically fail closed cleanly (`available: false`). |

---

## 2. File-Impact Plan (Stage 08)

1. `docs/project_handoff/application_story/stage08_literature_prerequisites.md` — This prerequisite & source boundary inventory.
2. `src/literature/__init__.py` — Isolated literature-assistant package marker.
3. `src/literature/source_manifest.py` — Allowlisted manifest over the 20 curated PDFs (`06 - Set Aside` excluded) and 4 committed project records (`Dataset/`, `app_runs/`, `.pth`, and legacy `BrainX-XAI_Phase1.pdf` excluded).
4. `src/literature/indexer.py` — Offline PDF page-level & Markdown section-level chunker + Ollama `nomic-embed-text:latest` embedding builder writing JSON/NumPy index to gitignored `results/app_runs/literature_index/`.
5. `src/literature/assistant.py` — Fail-closed offline RAG engine enforcing loopback-only Ollama checks, strict text-only query limits (no scan/upload context), clinical/patient-scan refusal boundary, untrusted-context XML isolation against prompt injection, abstention when unsupported, conflict preservation, and manifest-validated citations.
6. `src/api/app.py` — Isolated `GET /api/literature/status` and `POST /api/literature/ask` routes (no changes to existing inference/upload/health endpoints).
7. `frontend/literature_assistant.js`, `frontend/index.html`, `frontend/app.js`, `frontend/styles.css` — Compact secondary initially collapsed `"Research literature helper"` panel with zero chat persistence and clean unavailable states.
8. `src/evaluation/test_stage08_literature_assistant.py` — Bounded tests covering all 8 required verification scenarios.
