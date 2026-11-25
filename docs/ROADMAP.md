# Implementation Roadmap

This roadmap is the execution plan for the MVP. Implement one milestone at a time, verify its acceptance criteria, and only then move forward.

## Workflow for every milestone

1. Read `AGENTS.md` and `docs/PROJECT_SPEC.md`.
2. Read the current milestone below.
3. Ask the coding agent to implement **only that milestone**.
4. Review the diff and run the required tests/commands yourself.
5. Fix issues before moving on.
6. Update the status below and commit the completed milestone.

Do not ask an agent to implement the entire roadmap in one prompt.

## Status key

- `[ ]` Not started
- `[~]` In progress
- `[x]` Complete and verified

---

## Milestone 0 - Project foundation and database environment

**Status:** [x] Complete and verified

**Goal:** Create a clean Python project and a reproducible local PostgreSQL/pgvector environment.

### Tasks

- [x] Create the package skeleton from `PROJECT_SPEC.md` (only files needed now; no empty future modules).
- [x] Add `requirements.txt` with the agreed initial dependencies.
- [x] Add `.env.example` with Gemini API key and PostgreSQL settings.
- [x] Add `.gitignore` for `.env`, virtual environments, caches, local data, and generated artifacts.
- [x] Implement `config.py` to load/validate required settings without exposing their values.
- [x] Add `docker-compose.yml` for PostgreSQL + pgvector only, with persistent volume and health check.
- [x] Add `db/init.sql` with `CREATE EXTENSION vector` and the initial schema from `PROJECT_SPEC.md`.
- [x] Implement a minimal database connection/health check in `database.py`.
- [x] Add configuration tests.

### Acceptance criteria

- [x] A fresh clone can create a virtual environment and install dependencies.
- [x] `docker compose up -d` starts a healthy PostgreSQL instance with pgvector enabled.
- [x] The database schema can be initialized and inspected.
- [x] Missing environment variables produce safe, readable errors.
- [x] `.env` is ignored by Git; `.env.example` is tracked.
- [x] No Gemini call or document processing is implemented yet.

### Agent prompt

> Read `AGENTS.md`, `docs/PROJECT_SPEC.md`, and this milestone. Implement Milestone 0 only. Set up the Python package, requirements, environment example, gitignore, configuration validation, PostgreSQL/pgvector Docker Compose service, initial SQL schema, and a minimal database health check. Add configuration tests. Do not implement extraction, chunking, embeddings, search, or document management. Run the relevant tests and verify the database container/extension if Docker is available. Report files changed, commands run, results, and unresolved issues. Update this milestone's status only when verified. Do not start Milestone 1.

---

## Milestone 1 - PDF/DOCX extraction and chunking

**Status:** [x] Complete and verified

**Goal:** Produce clean, testable chunks without requiring Gemini or PostgreSQL.

### Tasks

- [x] Define small typed data models for extracted content and chunks in `models.py`.
- [x] Implement PDF extraction page by page with `pypdf`.
- [x] Implement DOCX extraction with paragraphs and tables using `python-docx`.
- [x] Implement conservative text normalization in `text_normalization.py`.
- [x] Implement extension validation and clear extraction exceptions.
- [x] Implement `overlap`, `sentence`, and `paragraph` chunkers.
- [x] Support `chunk_size` and `overlap` validation.
- [x] Preserve source order and PDF starting-page provenance.
- [x] Add small synthetic test fixtures for normal, empty, table-containing, and corrupt documents.
- [x] Write unit tests for extraction, normalization, and edge cases in all chunkers.

### Acceptance criteria

- [x] PDF and DOCX main text can be extracted.
- [x] DOCX tables are included in extracted text.
- [x] Empty/scanned PDF with no extractable text raises a clear no-text error; no OCR is attempted.
- [x] Unsupported extensions are rejected before extraction.
- [x] All three chunk strategies produce non-empty, ordered chunks.
- [x] Chunk size and overlap validation works, including `overlap < chunk_size`.
- [x] Oversized sentence/paragraph falls back to word-boundary splitting.
- [x] Unit tests run without Gemini credentials or a database.

### Agent prompt

> Read the project instructions/specification and implement Milestone 1 only. Build PDF and DOCX extraction, including DOCX tables and PDF page provenance; add conservative text normalization; implement all three chunking strategies with the exact behavior in PROJECT_SPEC.md; add validation and extraction exceptions; and create synthetic fixtures plus unit tests. Do not add Gemini or database operations. Run the tests and report coverage of the required edge cases. Update the roadmap status only after verification. Do not start Milestone 2.

---

## Milestone 2 - Gemini embedding integration

**Status:** [x] Complete and verified

**Goal:** Generate and validate document/query embeddings through the official Gemini SDK.

### Tasks

- [x] Implement `embeddings.py` using `google-genai`.
- [x] Configure `gemini-embedding-001`, 768 dimensions, and document/query task types.
- [x] Validate per-input token limit (2,048 tokens); split or reject oversized input instead of allowing silent truncation. (Oversized input is rejected.)
- [x] Implement bounded batching if supported by the current SDK/API limits; preserve input/output ordering.
- [x] Validate embedding count, dimensions, and finite numeric values.
- [x] Add limited retry/backoff for transient errors only. (Uses the SDK's built-in `HttpRetryOptions`.)
- [x] Add unit tests with a fake/mock Gemini client.

### Acceptance criteria

- [x] Document chunks use `RETRIEVAL_DOCUMENT`.
- [x] Search queries use `RETRIEVAL_QUERY`.
- [x] Both use exactly the same model and 768 dimensions.
- [x] No live API request occurs during unit tests.
- [x] Invalid dimensions, missing embeddings, and API failures raise controlled exceptions.
- [x] No text is silently truncated to fit model limits.

### Agent prompt

> Read the project instructions/specification and implement Milestone 2 only. Add a real Gemini embedding adapter using `google-genai` and `gemini-embedding-001`; use 768 output dimensions, `RETRIEVAL_DOCUMENT` for chunks, and `RETRIEVAL_QUERY` for queries. Read `GEMINI_API_KEY` from configuration and make real API calls in normal application use; do not add a separate approval flag. Validate the 2,048-token per-input limit and vector dimensions/values. Add bounded batching/retries only as supported by the current SDK/API. Mock the SDK in unit tests so tests do not require network access. Do not implement persistence or search. Run tests and report assumptions, SDK/API details verified, and results. Update the roadmap after verification. Do not start Milestone 3.

---

## Milestone 3 - Persistence and complete single-file indexing

**Status:** [x] Complete and verified

**Goal:** Connect extraction, chunking, embeddings, duplicate handling, and transactional database storage for one document.

### Tasks

- [x] Implement document/chunk repository methods in `database.py`. (`PostgresDocumentRepository`: duplicate lookup, insert, replace.)
- [x] Implement `duplicate_detector.py` with raw-file SHA-256 and normalized-content SHA-256.
- [x] Add source-path detection for reindexing an existing local file.
- [x] Implement duplicate options: `ask`, `skip`, `replace`, `cancel`. (`--replace-id` selects the target when several documents match.)
- [x] Implement `indexing_service.py` as orchestration; keep CLI logic thin.
- [x] Implement `index_documents.py --file ... --strategy ...` with argparse.
- [x] Generate and validate all embeddings before changing stored document rows.
- [x] Implement insert/replace in one transaction; use cascading chunks and rollback on failure.
- [x] Add readable output with chunks created, duration, and final status.
- [x] Add unit tests for the service using fake repository/embedder.
- [x] Add database integration tests for successful insert, duplicate handling, replace, and rollback.

### Acceptance criteria

- [x] Required single-file CLI command works. (Verified with the real Gemini API on `tests/fixtures/sample.pdf` and `sample.docx`.)
- [x] A successful run creates one document row and all corresponding chunk rows.
- [x] Re-running the same file detects the existing source/hash and applies the selected policy.
- [x] Whitespace-only differences in extracted text are detected by the normalized content hash.
- [x] No near-duplicate algorithm is added in this milestone.
- [x] If Gemini fails, no database rows are inserted or changed.
- [x] If SQL insertion fails, the previous version remains intact after rollback.
- [x] A failed document does not leave partial chunks.

### Agent prompt

> Read the project instructions/specification and implement Milestone 3 only. Implement the database repository, exact and normalized content hashing, duplicate prompts/policies, the indexing service, and the single-file `index_documents.py` CLI. Ensure all embeddings are generated and validated before database mutation, and replace/insert atomically in one transaction. Add unit tests with mocks and integration tests for database behavior. Do not implement search, folder indexing, or document management. Verify the CLI against a synthetic sample document using the real Gemini API when credentials are configured; use a mocked embedder for unit tests. Update the roadmap after verification. Do not start Milestone 4.

---

## Milestone 4 - Semantic search

**Status:** [x] Complete and verified

**Goal:** Search across all indexed chunks and display ranked results.

### Tasks

- [x] Implement `search_service.py`.
- [x] Add parameterized pgvector cosine-distance query. (`PostgresDocumentRepository.search_chunks` / `count_searchable_chunks` in `database.py`; static SQL, all values bound.)
- [x] Implement `search.py --query ... --top-k ...`.
- [x] Support optional filename filtering. (Case-insensitive exact match on the stored filename.)
- [x] Display similarity, filename, document/chunk identifiers, strategy, and chunk text. (Plus page number for PDFs.)
- [x] Handle empty query, invalid top-k, empty database, and no matching results.
- [x] Add service/SQL integration tests. (Run on private temporary copies of the tables, so existing documents are never read or changed.)
- [x] Evaluate search with a small known-answer synthetic dataset. (`tests/fixtures/search_corpus/`, `tests/test_search_live.py`: 9 of 9 paraphrased queries ranked the expected section first with the real Gemini API.)

### Acceptance criteria

- [x] Search embeds the query using `RETRIEVAL_QUERY` and the same model/dimensions as indexed chunks. (Also restricted in SQL to chunks embedded with the same model.)
- [x] Default top-k is 5; accepted range is 1-100.
- [x] Search returns results across all indexed documents by default.
- [x] Results are ordered by cosine distance and show `1 - distance` as cosine similarity.
- [x] All SQL values are parameterized.
- [x] Empty results print a helpful message without a traceback. (Exit 0; the query is not sent to Gemini when nothing is in scope.)
- [x] README examples can later use real search output from this database. (Verified against the development database with documents indexed in M3.)

### Agent prompt

> Read the project instructions/specification and implement Milestone 4 only. Add the search service and `search.py` CLI. Embed queries with `RETRIEVAL_QUERY`, query pgvector using cosine distance, default top-k to 5, allow 1-100, support optional filename filtering, and display meaningful metadata and similarity. Add validation and empty-result handling. Use parameterized SQL. Add tests with a fake embedder and database integration tests. Do not add answer generation, reranking, hybrid search, or folder indexing. Update the roadmap after verification. Do not start Milestone 5.

---

## Milestone 5 - Document management, folder indexing, and terminal UX

**Status:** [x] Complete and verified

**Goal:** Make the local tool convenient to use and maintain.

### Tasks

- [x] Implement `document_manager.py` and `manage_documents.py --list`. (Repository methods `list_documents` / `get_document` / `delete_document` in `database.py`.)
- [x] Implement document deletion by UUID with confirmation and explicit `--yes` bypass. (Without a terminal and without `--yes`, nothing is deleted; the prompt defaults to no.)
- [x] Add `--folder` support to `index_documents.py`. (`--file` and `--folder` are mutually exclusive.)
- [x] Add optional `--recursive` folder discovery. (`src/folder_indexing.py`; symbolic links to folders are not followed.)
- [x] Add `--interactive` mode using Rich: list files, choose files by number, select strategy, and set chunk configuration. (Selection like `1,3,5-7` or `all`; final confirmation names the Gemini data flow.)
- [x] Process each file independently with per-file success/skipped/failed status. (One transaction per file; a duplicate `cancel` stops the remaining batch.)
- [x] Reuse the exact same indexing service used by single-file mode. (`FolderIndexer` calls `IndexingService.index_file` for every file.)
- [x] Add tests for list/delete and folder discovery/partial failure. (107 new tests: `test_document_manager.py`, `test_manage_documents_cli.py`, `test_folder_indexing.py`, `test_terminal.py`, and folder/interactive cases in `test_index_documents_cli.py`.)

### Acceptance criteria

- [x] `manage_documents.py --list` displays ID, filename, path, strategy, chunk count, and timestamps. (Fits 80 columns without cropping; verified against the development database.)
- [x] Delete requires confirmation unless `--yes` is passed. (Prompt unit-tested with scripted answers; the no-terminal refusal and `--yes` path were run for real.)
- [x] Deleting a document deletes its chunks through the foreign key cascade. (Integration test on the real schema, plus a real CLI run on a disposable record: 3 chunks before, 0 after.)
- [x] Folder mode discovers only PDF/DOCX files and can optionally recurse.
- [x] Interactive mode allows a subset of files and one shared strategy/configuration to be selected. (Unit-tested with scripted Rich prompts; not run in a real console in this milestone.)
- [x] Folder processing continues after an individual file failure. (Corrupt, empty, Gemini, and database failures each fail only their file; also run for real.)
- [x] Batch summary reports succeeded, skipped, failed, ignored, and elapsed time.
- [x] Single-file and folder modes use the same service and behavior.

### Agent prompt

> Read the project instructions/specification and implement Milestone 5 only. Add document listing and deletion with confirmation, then add folder indexing and a lightweight Rich interactive selection flow. Support optional recursion, file selection, one shared chunk strategy/settings for the selected batch, and independent per-file processing. Reuse the existing indexing service; do not duplicate pipeline logic. Add unit/integration tests for deletion, folder discovery, and partial failure. Do not implement near-duplicate algorithms, a full-screen TUI, or a web UI. Update the roadmap after verification. Do not start Milestone 6.

---

## Milestone 6 - Hardening, documentation, and release readiness

**Status:** [x] Complete and verified

**Goal:** Make the project reproducible, demonstrable, and safe to hand to a reviewer/client.

### Tasks

- [x] Run the complete unit test suite. *(515 passed.)*
- [x] Run integration tests against the Docker Compose database. *(32 passed; 1 skipped: the opt-in live Gemini evaluation.)*
- [x] Verify rollback/replacement behavior manually. *(A `replace` of a stored 241-chunk document whose embedding failed (invalid API key) left its ID, strategy, `updated_at`, chunk count, and chunk-text checksum unchanged. SQL-failure rollback is covered by integration tests.)*
- [x] Verify no secrets are tracked or printed; inspect `git status` and tracked files. *(`.env` is ignored and absent from all history; no API keys or real passwords in history; no local absolute paths in tracked files. A wrong `POSTGRES_URL` error does not echo the URL or password.)*
- [x] Test from a clean environment using README instructions. *(Fresh clone, new venv, `pip install -r requirements.txt`, `cp .env.example .env`: 515 unit tests passed; the placeholder key gives a clean configuration error.)*
- [x] Write the English README with architecture diagram and all CLI examples.
- [x] Capture real indexing and search output from synthetic/public documents. *(README demo run on a separate, empty `demo_retrieval` database: 4 files indexed (12 chunks), 3 searches each ranked the expected section first, then duplicate skip, re-chunk replace (ID kept, 3 → 2 chunks), and delete (2 chunks cascaded). 17 Gemini requests in total.)*
- [x] Document limitations: no OCR, no RAG generation, no near-duplicate detection, one active strategy per source.
- [x] Verify Docker volume persistence across container restart. *(`docker compose down` + `up -d --wait` recreated the container; document count and embedding checksum were identical.)*
- [x] Review error messages and ensure tracebacks are not shown for expected user errors. *(18 cases run: missing/unsupported/empty files, invalid strategy/size/overlap, empty query, top-k 0/101, bad/unknown UUID, missing folder, DB unreachable, malformed URL, missing key, daily quota. All were one-line messages with exit 1 or 2 (0 for an empty DB), and none showed a traceback. One readability issue noted: the folder batch summary repeats long failure messages in full.)*
- [x] Add a short project demo scenario using at least three documents and several known queries. *(README "Demo": 4 synthetic documents, 9 known-answer queries.)*

### Acceptance criteria

- [x] A new user can install dependencies, configure `.env`, start the database, index, search, list, and delete using only the README. *(Install and configuration verified from a clean clone; index, search, list, and delete verified by running the README demo commands.)*
- [x] All unit tests pass.
- [x] Integration tests pass when the database is available.
- [x] Actual sample output is included; no fabricated output.
- [x] No `.env`, API key, password, or local absolute path is committed.
- [x] All mandatory requirements from PROJECT_SPEC.md are met or explicitly disclosed as incomplete.

### Agent prompt

> Read the project instructions/specification and implement Milestone 6 only. Do not add new product features. Harden the existing implementation, run unit and database integration tests, inspect security/secret handling, verify replacement/deletion and Docker persistence, and write the complete English README with architecture, setup, environment variables, all commands, limitations, tests, and real captured sample output. Do not fabricate test results or CLI output. Report any unverified requirements honestly. Update the roadmap after verification.

---

## Post-release enhancement - Table-of-contents filtering

**Status:** [x] Complete and verified

**Why:** With the `paragraph` strategy, ToC chunks (`2. Background & Objectives .... 7 / 3. Methodology .... 8`) ranked above the body text they point to, because they pack many section titles into a few hundred characters.

- [x] `remove_toc_entries()` in `text_normalization.py`. It judges one block as a whole: 3+ dot-leader lines with page numbers that never decrease and are not exactly `1, 2, 3, ...`. Questionnaire answer codes and two-column body lines are kept.
- [x] PDF: applied to the raw layout text of front-matter pages (the first `max(15, ceil(pages / 3))`).
- [x] DOCX: applied to the body text; paragraphs with Word ToC styles are skipped.
- [x] Unit tests for the filter and for PDF/DOCX extraction (no network, no database).
- [x] Spec, README, and limitations updated.

**Verification:** Full unit suite: 585 passed, 3 skipped (live Gemini tests). Before this change: 547 passed, 3 skipped. On a local folder of about 100 sample PDFs, extraction only (no API calls):
- Pages changed: only front-matter ToC / list-of-tables pages, in 18 files.
- Questionnaire appendices with dotted answer codes are unchanged.
- The body text of a two-column cover page with a side ToC is intact.
- Re-indexing and live search were not re-run as part of this check.

---

## Post-release enhancement - Short fragments and repeated text

**Status:** [x] Complete and verified

**Why:** Tiny chunks (word-split tails, stray page numbers) and PDF overlay glitches (`0049-pdf.pdf`: one phrase glued four times) add noise to the index and cost one Gemini request each.

- [x] `collapse_repeated_text()` in `text_normalization.py`, applied during PDF and DOCX extraction. It collapses a 20-300 character phrase that appears 3+ times glued together or on consecutive lines. Space-separated repeats (table cells) are kept.
- [x] Word-boundary fallback in `chunking.py`: a last piece under 80 characters is avoided by re-splitting the last two pieces evenly. `chunk_size` stays a hard maximum.
- [x] `chunk_document()` drops a PDF chunk under 50 characters that is the entire text of its page, unless it is the document's only chunk.
- [x] Unit tests (no network, no database).
- [x] Spec, README, and limitations updated.

**Not done as originally proposed:** "merge a short fragment into the preceding chunk". Chunks are packed greedily, so a short chunk exists because its neighbour was already full. Merging would exceed `chunk_size`. A merge pass that respects `chunk_size` was built and measured: it merged 0 chunks on the sample folder, so it was removed.

**Verification:** Full unit suite: 606 passed, 3 skipped (live Gemini tests). Before this change: 585 passed, 3 skipped. Sample folder (about 100 PDFs, extraction and chunking only, no API calls), `chunk_size` 1000:
- Chunks under 80 characters: `paragraph` 42 -> 22, `sentence` 36 -> 17, `overlap` 1 -> 1.
- Repeated-text collapse changed 3 pages, all overlay glitches (0049 p1-2, 0053 p3); identical table cells in 0045/0050 were kept.
- One divider page was dropped (`0044` p4, "PIONEERS OF PARTICIPATION CASE STUDIES").
- Re-indexing and live search were not re-run.

---

## Final release checklist

- [x] Single PDF indexing command works.
- [x] Single DOCX indexing command works.
- [x] All three chunking strategies work and are tested.
- [x] Chunk size/overlap are configurable and validated.
- [x] Gemini embeddings use the correct model, task types, token validation, and dimensions.
- [x] PostgreSQL/pgvector persistence works.
- [x] Semantic search returns ranked chunks from all indexed documents.
- [x] Duplicate detection and user decision work.
- [x] Failed embedding/DB operations do not leave partial document records.
- [x] Document list/delete works.
- [x] Folder indexing and interactive selection work.
- [x] Errors are readable and never expose secrets.
- [x] `.env` is excluded from Git.
- [x] Unit and integration tests pass.
- [x] README is complete and reproducible.
