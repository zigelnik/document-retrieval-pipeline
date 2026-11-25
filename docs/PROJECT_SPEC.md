# Document Indexing & Retrieval - Project Specification

**Status:** Agreed MVP specification  
**Application:** Local, single-user Python CLI  
**Target data scale:** Dozens to hundreds of documents; thousands to tens of thousands of chunks as a practical initial target, not a performance guarantee.

## 1. Goal

Build a local Python application that accepts PDF and DOCX files through the command line, extracts usable text, splits it into chunks, generates embeddings with Google's `gemini-embedding-001`, stores documents and vectors in PostgreSQL with pgvector, and performs semantic search across the indexed knowledge base.

The application also supports duplicate handling, folder indexing, listing indexed documents, and deleting a document with user confirmation.

## 2. Confirmed decisions and conservative assumptions

| Topic | Decision |
|---|---|
| Users | One local user; no accounts or multi-tenancy |
| Interface | CLI first; lightweight interactive terminal prompts using Rich for folder selection and confirmations |
| Database | PostgreSQL + pgvector, started through Docker Compose; Python runs on the host during development |
| Gemini integration | Use the real Gemini Developer API with `gemini-embedding-001` for normal indexing and search runs; unit tests may mock the SDK |
| Demo documents | Use synthetic or public sample documents for the take-home demonstration |
| Data flow | Extracted chunks and search query text are sent to Google's Gemini API to generate embeddings; the original PDF/DOCX file is not uploaded by this pipeline |
| PDF support | Text-based PDFs only. OCR is out of scope. Scanned/image-only PDFs produce a clear no-extractable-text error. |
| DOCX support | Main document paragraphs and tables. Embedded images, charts, and complex object extraction are out of scope. |
| Expected scale | Medium: dozens to hundreds of files; initial testing should cover at least several hundred chunks |
| Active chunking strategy | One active indexed representation per source path. Reindexing/re-chunking replaces the prior representation after confirmation. |
| Search | Search all indexed chunks by default; top-k defaults to 5 and is overridable by CLI |
| Near-duplicate algorithm | Not in MVP. Exact file hash and normalized extracted-text hash only. Similarity-based detection is a later enhancement. |
| RAG generation | Out of scope. The application retrieves chunks; it does not generate answers with an LLM. |

## 3. Scope

### Must-have functionality

1. `index_documents.py` accepts a single PDF/DOCX file through CLI.
2. Extract clean text and reject missing, unsupported, corrupt, or empty documents clearly.
3. Implement the three required chunking strategies: `overlap`, `sentence`, and `paragraph`.
4. Generate Gemini embeddings and persist them in PostgreSQL/pgvector.
5. Search all indexed active chunks using vector similarity.
6. Read secrets/configuration from `.env`; never commit secrets.
7. Handle operational, validation, API, and database errors safely.
8. Provide unit tests for extraction, chunking, validation, and error behavior.
9. Provide Docker Compose for PostgreSQL + pgvector.
10. Provide a complete English README, installation/run examples, sample output, and test instructions.

### Additional MVP functionality

- Configurable chunk size and overlap.
- Duplicate detection and interactive `skip`, `replace`, or `cancel` decision.
- Top-k search results, default 5.
- List indexed documents and delete a selected document with confirmation.
- Folder indexing with optional interactive file selection and a shared strategy.
- Human-readable progress, chunk counts, skipped/failed counts, and elapsed time.

### Explicitly out of scope

- OCR for scanned PDFs.
- Web UI, desktop GUI, REST API, authentication, and multi-user access.
- RAG answer generation, summarization, agents, LangChain, or LangGraph.
- Multiple simultaneously active chunking strategies for the same source document.
- Automatic content replacement based on fuzzy/near-duplicate similarity.
- Hybrid keyword + vector search, reranking, and advanced retrieval evaluation frameworks.
- Distributed processing, background workers, and microservices.

## 4. CLI contract

The following command names and flags form the intended interface. Keep help output accurate and include examples in the README.

### Index one document

```bash
python index_documents.py --file ./docs/example.pdf --strategy paragraph
python index_documents.py --file ./docs/example.pdf --strategy overlap --chunk-size 1000 --overlap 200
python index_documents.py --file ./docs/example.docx --strategy sentence --chunk-size 1000
```

Rules:

- `--file` is required when not using `--folder`.
- `--strategy` choices: `overlap`, `sentence`, `paragraph`.
- `--strategy` is required for non-interactive single-file indexing.
- `--chunk-size` is a positive integer measured in **characters**, default `1000`.
- `--overlap` is a non-negative integer measured in characters, default `200`; it applies only to `overlap`.
- For `overlap`, require `0 <= overlap < chunk_size`.
- Reject `--overlap` values that are nonsensical for the selected strategy; do not silently apply them.
- Do not promise that character count equals token count. Validate Gemini's actual token limit before embedding.

### Duplicate policy

```bash
python index_documents.py --file ./docs/example.pdf --strategy paragraph --on-duplicate ask
python index_documents.py --file ./docs/example.pdf --strategy paragraph --on-duplicate skip
python index_documents.py --file ./docs/example.pdf --strategy paragraph --on-duplicate replace
```

Allowed values: `ask`, `skip`, `replace`, `cancel`.

- Default: `ask` in an interactive terminal.
- If `ask` is requested without an interactive terminal, exit with a clear instruction to choose an explicit policy. Never hang waiting for input in automation.
- `cancel` exits without changes.
- `skip` leaves the database unchanged.
- `replace` replaces the selected existing logical document and its chunks. If multiple duplicate candidates exist, require the user to select the target in interactive mode or specify its document ID through an explicit replacement option. Never guess which record should be replaced.
- If the source path already exists but the file content or strategy changed, treat it as a reindex/replacement candidate and ask before changing stored data.
- The MVP does not provide a `keep both` option. This avoids multiple active copies of the same source and duplicated retrieval results. It can be considered later as versioning functionality.

### Folder indexing (Milestone 5)

```bash
python index_documents.py --folder ./docs --strategy paragraph
python index_documents.py --folder ./docs --recursive --strategy overlap --chunk-size 1000 --overlap 200
python index_documents.py --folder ./docs --interactive
```

Rules:

- Scan `.pdf` and `.docx` files only; ignore unsupported extensions and report how many were ignored.
- `--recursive` controls whether subdirectories are included.
- `--interactive` lists discovered files, allows selection by number, and lets the user select one strategy and shared chunk settings for the batch.
- Use Rich for readable tables/progress/prompts, not a full-screen TUI framework.
- Process each file independently. Report success, skipped, and failed files separately.
- A failure on one document must not stop processing the remaining selected documents.

### Search

```bash
python search.py --query "login issue"
python search.py --query "How do I reset a password?" --top-k 10
python search.py --query "VPN connection failure" --filename troubleshooting.docx
```

Rules:

- `--query` is required and must not be empty/whitespace.
- `--top-k` is a positive integer, default `5`; cap it at `100` for this CLI.
- Optional `--filename` filters results by stored filename.
- Search all indexed chunks by default.
- Return document/chunk identifiers, filename, chunk index, strategy, cosine similarity, and chunk text.
- Do not add a similarity threshold in the MVP. A top-k result is only the nearest result, not a guarantee of relevance.
- If the database has no chunks or no results match a filter, print a helpful message and exit successfully.

### Document management

```bash
python manage_documents.py --list
python manage_documents.py --delete <DOCUMENT_UUID>
python manage_documents.py --delete <DOCUMENT_UUID> --yes
```

Rules:

- `--list` displays document ID, filename, source path, strategy, chunk count, and created/updated timestamps.
- `--delete` requires confirmation by default and reports the number of chunks that will be deleted.
- `--yes` explicitly bypasses the prompt for scripted use.
- Deleting a document cascades to all its chunks.
- Individual chunk deletion and delete-all are out of scope for the MVP.

## 5. Chunking specification

All chunk sizes and overlap values are in characters. Chunks must be non-empty, preserve text order, and avoid splitting words where practical.

### `overlap`

- Split text into approximately `chunk_size` character windows.
- Consecutive chunks overlap by `overlap` characters.
- Move boundaries to whitespace where practical; a single unusually long token may need a hard boundary.
- Validate `chunk_size > 0` and `0 <= overlap < chunk_size`.

### `sentence`

- Split into sentences using a sentence-boundary implementation that does not naively split on every period.
- Handle common abbreviations, decimal numbers, punctuation, and newline boundaries as reasonably as possible.
- Pack consecutive sentences into a chunk until adding another sentence would exceed `chunk_size`.
- If one sentence exceeds `chunk_size`, split that sentence at word boundaries as a fallback.

### `paragraph`

- Split on paragraph boundaries, not every newline within wrapped lines.
- Pack consecutive paragraphs until adding another paragraph would exceed `chunk_size`.
- If one paragraph exceeds `chunk_size`, split it at word boundaries as a fallback.

### Short fragments

- `chunk_size` stays a hard maximum; short fragments are never fixed by exceeding it.
- When the word-boundary fallback for an oversized sentence/paragraph would leave a last piece under 80 characters, the last two pieces are re-split evenly at a word boundary.
- A PDF chunk under 50 characters that is the entire text of its page (a stray page number, "Page 1 of 2") is dropped and chunk indexes are renumbered. A document's only chunk is never dropped.

### Chunk provenance

- PDF chunks should retain the first/source page number where the chunk begins when available.
- DOCX `page_number` is `NULL` because DOCX pagination is layout-dependent and cannot be reliably established by `python-docx` alone.
- Additional provenance can be stored in `metadata` JSONB.

## 6. Extraction and text normalization

### PDF

- Use `pypdf` and extract text page by page.
- Preserve page boundaries/provenance sufficiently to assign the starting page to a chunk.
- If every page yields empty/whitespace text, report that the PDF has no extractable text and do not call Gemini or insert database rows.
- OCR is not implemented. Scanned/image-only PDFs are unsupported in the MVP.

### DOCX

- Use `python-docx`.
- Extract body paragraphs and table content. Table text must not be silently omitted.
- Preserve approximate body order when reading paragraphs and tables.
- If no meaningful text is extracted, report it and do not call Gemini or insert database rows.

### Cleaning

- Normalize Unicode to NFC.
- Normalize line endings.
- Remove null/control characters that are not meaningful whitespace.
- Collapse repeated horizontal whitespace while preserving paragraph boundaries.
- Strip empty leading/trailing whitespace.
- Do not aggressively remove headers, footers, numbers, or punctuation with heuristics that may delete meaningful content.
- One narrow exception: drop table-of-contents entry lines (title, dot leader of 4+ dots, page number), because ToC chunks pack many section titles into little text and outrank the body text in semantic search. The filter is deliberately conservative:
  - It judges a whole block (one PDF page, or the whole DOCX body). It removes lines only when the block has at least 3 candidate lines whose arabic page numbers never decrease and are not exactly `1, 2, 3, ...`. This keeps questionnaire answer codes and numbered lists.
  - PDF: only front-matter pages (the first `max(15, ceil(pages / 3))`) are filtered. It runs on the raw layout text, so a line holding body text beside a ToC column (a wide gap after 20+ characters) is kept.
  - DOCX: paragraphs with Word's built-in ToC styles (`TOC 1`-`TOC 9`, `TOC Heading`) are skipped as well.
  - A `Contents` / `Table of Contents` heading is removed only together with its entries.
- A second narrow exception: collapse a phrase (20-300 characters, at least 8 distinct letters) that appears 3+ times back to back, glued together or on consecutive lines, to one copy. This is a PDF overlay glitch (the same text drawn several times in one place). Copies separated by spaces on one line are identical table cells and are kept.
- Treat a corrupted/unreadable file as an extraction error, not as an empty document.

## 7. Embedding configuration and data flow

| Setting | Value |
|---|---|
| SDK | `google-genai` |
| Model | `gemini-embedding-001` |
| Output dimensions | `768` |
| Document task type | `RETRIEVAL_DOCUMENT` |
| Query task type | `RETRIEVAL_QUERY` |
| Per-input token limit | `2048` tokens |
| Default behavior on over-limit input | Reject or split before embedding; never silently truncate |

Use the Gemini Developer API with `GEMINI_API_KEY` and the official `google-genai` Python SDK. Configure output dimensionality explicitly as 768 for both document and query embeddings. Validate that every returned vector has exactly 768 finite values.

Use task types asymmetrically: `RETRIEVAL_DOCUMENT` when embedding stored chunks and `RETRIEVAL_QUERY` when embedding search queries. Keep the model, dimension, and task type definitions centralized in the embedding module/configuration.

Use bounded embedding batches if supported by the installed SDK and current API limits. Preserve the order between input chunks and returned embeddings. Retry transient rate-limit/server errors a limited number of times with exponential backoff and jitter. Do not retry permanent invalid-input/authentication errors indefinitely.

### Data flow note

- The application extracts and chunks documents locally.
- It sends each chunk's text to the Gemini Developer API to generate an embedding; it does not upload the original PDF/DOCX file as part of this flow.
- During search, the user's query text is also sent to Gemini to generate its query embedding.
- Use synthetic or public sample documents for the take-home demonstration.
- The README must disclose that chunk text and search queries are transmitted to Google's Gemini API. Do not describe the application as fully local or add a second approval flag that prevents the required Gemini integration from running.

The application still runs locally and stores document text and embeddings in the local PostgreSQL database. The embedding-generation step requires an internet connection and a valid `GEMINI_API_KEY`.

## 8. Duplicate detection and replacement behavior

MVP duplicate detection has two deterministic levels:

1. `file_hash`: SHA-256 of original file bytes. Detects byte-identical files.
2. `content_hash`: SHA-256 of normalized extracted text. Detects equal extracted text despite inconsequential whitespace/newline differences or different container formats.

Normalization for `content_hash`:

- Unicode NFC.
- Normalize CRLF/CR to LF.
- Collapse consecutive whitespace runs to a single space.
- Strip leading/trailing whitespace.
- Preserve case and punctuation to avoid equating meaningfully different technical text.

The same `source_path` is also checked to detect reindexing or changed content at an existing location. Store a canonical absolute path (`Path.resolve()`) for this local-only application. Filenames are not globally unique and must not be used as the only document identity.

When a duplicate candidate is detected, show the existing document's ID, filename, source path, strategy, chunk count, and timestamps, then offer `skip`, `replace`, or `cancel`. If more than one candidate exists, require explicit target selection. No destructive action may be inferred from a similarity score.

Near-duplicate detection (e.g. word-shingle Jaccard, MinHash, or SimHash) is deferred. If added later, it must only produce a warning for human review, never an automatic replacement.

## 9. Database design

Use two tables: `documents` for document-level identity/configuration and `document_chunks` for searchable text/vector records. Use UUIDs generated by the Python application for document IDs.

The schema below is the initial schema. It can live in `db/init.sql` and be mounted into the PostgreSQL container's initialization directory.

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY,
    filename TEXT NOT NULL,
    source_path TEXT NOT NULL UNIQUE,
    file_hash CHAR(64) NOT NULL,
    content_hash CHAR(64) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes >= 0),
    split_strategy TEXT NOT NULL
        CHECK (split_strategy IN ('overlap', 'sentence', 'paragraph')),
    chunk_size INTEGER NOT NULL CHECK (chunk_size > 0),
    overlap INTEGER NOT NULL DEFAULT 0 CHECK (overlap >= 0),
    embedding_model TEXT NOT NULL,
    embedding_dimensions INTEGER NOT NULL CHECK (embedding_dimensions = 768),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (overlap < chunk_size)
);

CREATE INDEX IF NOT EXISTS idx_documents_file_hash
    ON documents (file_hash);

CREATE INDEX IF NOT EXISTS idx_documents_content_hash
    ON documents (content_hash);

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_text TEXT NOT NULL CHECK (BTRIM(chunk_text) <> ''),
    embedding VECTOR(768) NOT NULL,
    filename TEXT NOT NULL,
    split_strategy TEXT NOT NULL
        CHECK (split_strategy IN ('overlap', 'sentence', 'paragraph')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    page_number INTEGER NULL CHECK (page_number IS NULL OR page_number > 0),
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id
    ON document_chunks (document_id);
```

Required chunk fields `id`, `chunk_text`, `embedding`, `filename`, `split_strategy`, and `created_at` are present. Additional fields support document lifecycle, ordering, provenance, and model consistency.

### Vector search

Use cosine distance with pgvector's `<=>` operator:

```sql
SELECT
    c.id,
    c.document_id,
    c.filename,
    c.chunk_index,
    c.split_strategy,
    c.chunk_text,
    1 - (c.embedding <=> %s::vector) AS cosine_similarity
FROM document_chunks AS c
ORDER BY c.embedding <=> %s::vector
LIMIT %s;
```

The actual implementation must bind vector and limit values using psycopg parameters; do not interpolate them into SQL strings. If filename filtering is used, add it as a parameterized `WHERE` condition.

Start with exact nearest-neighbor search. For the expected medium/small dataset this keeps behavior simple and gives exact vector ranking. Add an HNSW index only after a measured need or a demonstrated performance test. If HNSW is added, use the cosine operator class `vector_cosine_ops` and compare results/latency against exact search.

### Transaction behavior

- Extract, clean, chunk, and generate/validate all embeddings before changing an existing document's stored rows.
- In one database transaction, insert/update the document row, delete its old chunks if replacing, insert all new chunks, and commit.
- On any SQL error, roll back. The previous document and chunks must remain intact.
- A failed embedding operation must result in no database changes for that document.
- Folder indexing uses a separate transaction per document, not one transaction for the entire folder.

## 10. Error handling and CLI output

Use application-specific exceptions (e.g. `ConfigurationError`, `UnsupportedFileTypeError`, `DocumentExtractionError`, `NoExtractableTextError`, `ChunkingValidationError`, `EmbeddingError`, `DatabaseConnectionError`, `DuplicateDocumentError`, `DocumentNotFoundError`).

Expected behavior:

| Case | Behavior |
|---|---|
| Missing file | Clear message; non-zero exit code |
| Unsupported file type | Reject before extraction; non-zero exit code |
| Corrupt/unreadable PDF or DOCX | Clear extraction error; no DB changes |
| No extractable text | Explain that OCR is not supported; no Gemini call or DB changes |
| Invalid strategy/chunk size/overlap | Show validation error and valid choices |
| Missing `GEMINI_API_KEY` | Configuration error without printing values |
| Missing `POSTGRES_URL` | Configuration error without printing values |
| Gemini auth/invalid-input failure | Clear embedding error; do not retry indefinitely |
| Gemini rate limit/transient server error | Limited retry with backoff, then fail cleanly |
| Wrong embedding dimension/non-finite values | Reject before DB insertion |
| PostgreSQL connection failure | Clear connection error without printing URL/password |
| SQL insert/update failure | Roll back document transaction |
| Empty query / invalid top-k | Validation error |
| Empty database / no filtered results | Helpful message; no traceback |
| Delete missing document ID | Helpful not-found message |

Successful indexing output should show filename, strategy, chunk size, number of chunks, embedding count, elapsed time, and success status. Folder runs should show per-file status plus totals. Do not print full document content as progress output.

## 11. Configuration and environment

`.env.example` should document all settings. At minimum:

```dotenv
GEMINI_API_KEY=replace_me
POSTGRES_URL=postgresql://document_app:change_me@127.0.0.1:5432/document_retrieval
POSTGRES_USER=document_app
POSTGRES_PASSWORD=change_me
POSTGRES_DB=document_retrieval
POSTGRES_PORT=5432
```

Non-secret defaults may remain in `config.py`:

- Model: `gemini-embedding-001`
- Dimensions: `768`
- Chunk size: `1000`
- Overlap: `200`
- Search top-k: `5`
- Maximum CLI top-k: `100`

`.gitignore` must include `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, local database volumes/data directories, and generated files. Commit `.env.example`, never `.env`.

## 12. Technical stack

Initial dependencies:

```text
google-genai
psycopg[binary]
pgvector
pypdf
python-docx
python-dotenv
rich
pytest
```

Use Python 3.11 or newer. Use the official `google-genai` SDK. Use `argparse` for CLI parsing and Rich for terminal output/prompts. Do not add a full-screen terminal UI framework.

Docker Compose should start only PostgreSQL with a pgvector-enabled image, a named persistent volume, published local port, and `pg_isready` health check. Run the Python CLI on the host for the MVP. Use this as the initial Compose definition:

```yaml
services:
  db:
    image: pgvector/pgvector:pg16
    container_name: document-retrieval-db
    environment:
      POSTGRES_DB: ${POSTGRES_DB:-document_retrieval}
      POSTGRES_USER: ${POSTGRES_USER:-document_app}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:?Set POSTGRES_PASSWORD in .env}
    ports:
      - "127.0.0.1:${POSTGRES_PORT:-5432}:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data
      - ./db/init.sql:/docker-entrypoint-initdb.d/001_init.sql:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U $${POSTGRES_USER} -d $${POSTGRES_DB}"]
      interval: 5s
      timeout: 5s
      retries: 10

volumes:
  postgres_data:
```

Add `POSTGRES_PORT=5432` to `.env.example`. The port is published on `127.0.0.1` only, so the database is not reachable from other machines; `POSTGRES_URL` therefore uses `127.0.0.1` rather than `localhost`, which may resolve to IPv6 `::1` first (on Windows a refused `::1` connection adds several seconds to every connection). The official PostgreSQL image runs files in `/docker-entrypoint-initdb.d` only when the data directory is first initialized. Changing `db/init.sql` does not automatically migrate an existing named volume. For this small project, document that schema changes require a deliberate migration; deleting the volume with `docker compose down -v` is destructive and only appropriate for disposable development data.

When using `pgvector` with psycopg 3, register the vector adapter on each connection (or connection pool) before passing vectors to SQL.

## 13. Intended project structure

```text
document-retrieval-pipeline/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── docker-compose.yml
├── index_documents.py
├── search.py
├── manage_documents.py
├── db/
│   └── init.sql
├── docs/
│   ├── PROJECT_SPEC.md
│   └── ROADMAP.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── exceptions.py
│   ├── models.py
│   ├── extractors.py
│   ├── text_normalization.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── database.py
│   ├── duplicate_detector.py
│   ├── indexing_service.py
│   ├── search_service.py
│   └── document_manager.py
└── tests/
    ├── conftest.py
    ├── fixtures/
    │   ├── sample.pdf
    │   ├── sample.docx
    │   ├── empty.pdf
    │   └── table_sample.docx
    ├── test_config.py
    ├── test_extractors.py
    ├── test_text_normalization.py
    ├── test_chunking.py
    ├── test_duplicates.py
    ├── test_indexing.py
    └── test_search.py
```

Only create a module when the corresponding milestone needs it. The final target structure is not a reason to create empty placeholder files at the start.

## 14. README acceptance requirements

The final README must be in English and include:

1. Project purpose and scope.
2. Architecture overview/diagram.
3. Prerequisites and installation instructions.
4. Docker Compose database startup and shutdown commands.
5. `.env` setup, including the Gemini API key, and a clear note that extracted chunks and search queries are sent to Gemini for embedding.
6. Supported file types and OCR limitation.
7. All three chunking strategies and parameter behavior.
8. Single-file and folder indexing examples.
9. Duplicate handling examples.
10. Search examples and explanation of returned scores.
11. Document listing/deletion examples.
12. Test commands, including integration test prerequisites.
13. Actual sample indexing output and actual search results from the database.
14. Known limitations and future improvements.

Do not fabricate sample output. Capture it from a real local run with synthetic/public sample documents.

## 15. Official technical references

- [Gemini Embedding 001 model](https://ai.google.dev/gemini-api/docs/models/gemini-embedding-001)
- [Gemini embeddings guide](https://ai.google.dev/gemini-api/docs/embeddings)
- [pgvector documentation](https://github.com/pgvector/pgvector)
- [pgvector-python](https://github.com/pgvector/pgvector-python)
- [pypdf documentation](https://pypdf.readthedocs.io/)
- [python-docx documentation](https://python-docx.readthedocs.io/)
- [psycopg 3 documentation](https://www.psycopg.org/psycopg3/docs/)
