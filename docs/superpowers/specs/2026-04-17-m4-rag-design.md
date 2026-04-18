# M4 — RAG Ingest + Query Design

**Date:** 2026-04-17
**Milestone:** M4 — RAG Ingest + Query
**Status:** Design approved; ready for implementation plan
**Depends on:** M3 (persistence — landed)
**Blocks:** M5 (Validator), M6 (Memory), M7 (NPC agents)

---

## Goal

Land a self-contained `src/chrome_and_neon/rag/` module that ingests Cyberpunk RED rulebook PDFs into a Chroma vector store with rich metadata, and answers filtered nearest-neighbor queries against that store. M5's validator and the DM/NPC agents will consume it in later milestones.

**No agent wiring in M4.** M4 ships the library plus a CLI for ingest and a `rag-query` command for smoke/debug. DM and validator start calling `rag.query()` in M5.

---

## Scope

**In scope:**

- PDF → chunks → embeddings → Chroma upsert pipeline
- Layout-aware chunking via `unstructured` with heading-derived `section` metadata
- Ollama-based embedder (via the `openai` SDK with `base_url` swap); swappable behind an `Embedder` protocol
- `query()` function with `chunk_type` and `book` filters
- CLI: `ingest` and `rag-query`
- Config: new `[embedder]` section in `config/models.toml`
- Tests: unit + integration with a stub embedder; optional smoke against real Ollama

**Out of scope (deferred):**

- Agent wiring (M5+)
- Per-campaign world-lore collection (M6)
- Gig-generator queries (M8+)
- Hybrid keyword + vector search; cross-encoder reranking (not needed at this corpus size)

---

## Locked design decisions

| Decision | Choice | Rationale |
|---|---|---|
| Embedder backend | Ollama local via `openai` SDK with `base_url=http://localhost:11434/v1` | User has a 7900 XTX (24 GB VRAM) via ROCm; keeps one API secret (OpenRouter); offline; zero marginal cost |
| Embedder model | `mxbai-embed-large` (1024 dim) | Best quality on Ollama; ~40 ms per query on this GPU |
| Chunker | `unstructured` (already an optional dep) | Layout-aware → heading-derived `section` metadata; CP RED books have clean headings |
| Chunk size / overlap | 800 tokens / 100 overlap | Standard RAG defaults; tunable later |
| Chunk type taxonomy | `rules`, `lore`, `adventure`, `npc_dossier`, `solo_rules` | Pre-existing decision — see `project_rag_chunk_tagging.md` memory |
| Chunk ID scheme | `sha256(book + page + chunk_index_within_page)[:16]` | Deterministic → re-ingest upserts the same IDs, no duplicates |
| Chroma layout | Single global persistent collection `rulebooks` at `data/chroma/rulebooks/` | CLAUDE.md specifies a global rulebook collection; per-campaign collections are M6+ |
| Re-ingest semantics | Idempotent by default; `--replace` flag deletes all chunks for the book before re-ingesting | Explicit; no silent garbage collection |
| `Embedder` abstraction | `Protocol` + `OllamaEmbedder` impl + `StubEmbedder` for tests | Matches M3's `ChatFn` DI pattern; tests run offline |
| `rag/` import discipline | No imports from `agents/` or `openrouter.py` | Parallels the `rules/` + `state/` invariant |
| M4 scope boundary | Library + CLI only; no DM/validator wiring | Keeps milestone self-contained; DM wiring lands in M5 alongside validator |

---

## Architecture

`src/chrome_and_neon/rag/` — flat module of free functions, matching `state/`'s style.

```
rag/
├── __init__.py          # public re-exports
├── embedder.py          # Embedder protocol; OllamaEmbedder; StubEmbedder
├── chunker.py           # PDF → list[RawChunk] via `unstructured`
├── store.py             # Chroma PersistentClient; RulebookStore helpers
├── ingest.py            # ingest_pdf pipeline → IngestReport
└── query.py             # query() → list[Citation]
```

**Dependency rule:** `rag/` imports only from `chrome_and_neon.config` plus external deps (`chromadb`, `pypdf`, `unstructured`, `openai`). Nothing in `agents/`, `orchestrator/`, or `openrouter.py` touches `rag/` in M4.

---

## Data model

### `ChunkType`

```python
ChunkType = Literal["rules", "lore", "adventure", "npc_dossier", "solo_rules"]
```

### Chunk metadata (stored in Chroma)

```python
class ChunkMetadata(TypedDict):
    book: str           # user-supplied via --book, e.g. "Cyberpunk RED Core"
    page: int           # 1-indexed
    section: str        # e.g. "Combat > Critical Injuries"; empty if none detected
    chunk_type: ChunkType
    source_path: str    # relative path to the PDF
```

### `Citation` — query result

```python
@dataclass(frozen=True)
class Citation:
    text: str
    book: str
    page: int
    section: str
    chunk_type: ChunkType
    score: float        # cosine similarity
```

### `IngestReport` — ingest summary

```python
class IngestReport(BaseModel):
    book: str
    chunks_upserted: int
    pages: int
    elapsed_s: float
```

### `Embedder` protocol

```python
class Embedder(Protocol):
    dim: int
    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...
```

- `OllamaEmbedder` — wraps the `openai` SDK with `base_url` + `api_key="ollama"`. Callers pass all texts to `embed_batch()`; OllamaEmbedder internally slices into sub-batches of `batch_size` and issues one `client.embeddings.create` call per slice. `dim` is validated against the first response.
- `StubEmbedder(dim=16)` — deterministic vectors from `hash(text)` for tests.

### `RulebookStore`

Thin wrapper around `chromadb.PersistentClient`:

- `RulebookStore.open(data_dir)` — ensures `data/chroma/rulebooks/` exists, returns a handle with a lazy-created `rulebooks` collection.
- `.upsert(ids, embeddings, documents, metadatas)` — passthrough to `collection.upsert`.
- `.query(embedding, top_k, where)` — passthrough; returns raw Chroma results.
- `.delete_by_book(book)` — used by `--replace`.

---

## Ingest pipeline

```
ingest_pdf(pdf_path, book, chunk_type, *, embedder, store, replace=False) → IngestReport
  1. If replace: store.delete_by_book(book)
  2. Parse PDF → per-page elements via unstructured.partition_pdf
  3. For each page:
     a. Group elements into ~800-token chunks with 100-token overlap
     b. Carry the nearest preceding heading element as `section`
  4. Compute deterministic IDs: sha256(book + page + chunk_idx)[:16]
  5. embedder.embed_batch(texts)  # one call with the full list; embedder handles internal batching
  6. store.upsert(ids, vectors, texts, metadatas)
  7. Return IngestReport(book, chunks_upserted, pages, elapsed_s)
```

`IngestReport` is a pydantic model; the CLI prints it as a one-line summary.

---

## Query API

```python
def query(
    text: str,
    *,
    chunk_types: Sequence[ChunkType],
    top_k: int = 5,
    book: str | Sequence[str] | None = None,
    embedder: Embedder,
    store: RulebookStore,
) -> list[Citation]:
    ...
```

- `chunk_types` is **required** — callers must be explicit about which pool to search.
- `book` accepts one or many book names; maps to `where={"book": {"$in": [...]}}`.
- Returns `list[Citation]` sorted by `score` descending. Empty list if no matches.

No role-specific convenience functions (`query_rules`, etc.) in M4 — agents in M5 will build their own typed wrappers if needed.

---

## CLI

### `ingest`

```
chrome-and-neon ingest <pdf_path> \
    --book "<Book Name>" \
    --type <rules|lore|adventure|npc_dossier|solo_rules> \
    [--replace]
```

- Errors if `<pdf_path>` doesn't exist.
- Prints `Ingested 412 chunks from Cyberpunk RED Core (127 pages) in 142.3s`.
- `--replace` deletes all chunks with `metadata.book == <book>` before ingesting.

### `rag-query` (smoke/debug)

```
chrome-and-neon rag-query "<query text>" \
    --type <rules|lore|...> [--type ...] \
    [--top-k 5] \
    [--book "<name>"]
```

Prints each citation as:

```
[0.87] Core p.47 §Combat > Critical Injuries
       A critical injury is applied when...
```

---

## Config

Extend `config/models.toml`:

```toml
[embedder]
base_url = "http://localhost:11434/v1"
model = "mxbai-embed-large"
api_key = "ollama"        # dummy; openai SDK requires one
batch_size = 64
dim = 1024                # must match model output; validated at OllamaEmbedder init
```

Add an `EmbedderConfig` pydantic model to `config.py`, exposed as `Settings.models.embedder`. `.env` unchanged — no new secret.

---

## Testing strategy

All tests use `tmp_path` for the data dir and the `StubEmbedder` — no network, no Ollama daemon required.

- `tests/test_rag_embedder.py`
  - `StubEmbedder` returns deterministic same-shape vectors for identical text
  - `OllamaEmbedder.__init__` wires `base_url`, `model`, `batch_size` into the `openai` client (mock the client)
- `tests/test_rag_chunker.py`
  - Stubbed `unstructured.partition_pdf` → chunks grouped at 800 tokens, overlap=100, `section` carried from nearest heading
  - Empty PDF returns empty list
  - Chunks without a preceding heading get `section=""`
- `tests/test_rag_store.py`
  - `RulebookStore.open(tmp_path)` creates `data/chroma/rulebooks/`
  - `upsert` + `query` round-trip with `StubEmbedder`
  - `delete_by_book` removes only the targeted book's chunks
- `tests/test_rag_ingest.py`
  - Fixture PDF (or mocked partition) → chunks land in the store with correct metadata
  - Re-ingest is idempotent (same IDs upserted, count unchanged)
  - `--replace` wipes then reloads
- `tests/test_rag_query.py`
  - `chunk_types` filter restricts results
  - `book` filter restricts results
  - `top_k` respected
  - Results sorted by score descending
- `tests/test_cli_rag.py`
  - `ingest` command with stub embedder injected
  - `rag-query` command output format
  - Missing PDF → nonzero exit, clear error message
- **Smoke (opt-in):** `tests/smoke/test_ollama_real.py`, skipped unless `CHROME_NEON_SMOKE_OLLAMA=1` — ingest one real PDF, run a real query.

---

## Verification plan

- Full suite passes: `uv run pytest`
- Ruff clean: `uv run ruff check . && uv run ruff format --check .`
- Mypy clean on `rag/` (add to strict overrides in `pyproject.toml`): `uv run mypy src/chrome_and_neon/rag`
- Manual smoke:

  ```bash
  uv run chrome-and-neon ingest data/rulebooks/RTG-CPR-CyberpunkRedCore-Digitalv1.25.pdf \
      --book "Cyberpunk RED Core" --type rules
  uv run chrome-and-neon rag-query "how do critical injuries work" --type rules
  ```

---

## Deferred / future work

- **Hybrid keyword + vector search** — not needed at 12-PDF scale.
- **Cross-encoder reranking** — M5 may add it for validator citations.
- **Per-campaign lore collection** — M6 memory layer.
- **Gig-generator-specific chunking** — M8 when gig generation lands.
- **Chunk expiration / GC** — rulebook corpus is stable; no GC needed.
