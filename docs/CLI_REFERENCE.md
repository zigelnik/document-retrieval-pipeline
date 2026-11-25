# CLI Reference and Error Handling

Running notes on every command action and every handled error case. Update
this file whenever a milestone adds a command, an option, or an error path.

**Last updated:** Milestone 4 (semantic search).

Contents:

1. [Commands](#1-commands)
2. [Exit codes](#2-exit-codes)
3. [Error handling](#3-error-handling)
4. [Planned commands (not implemented yet)](#4-planned-commands-not-implemented-yet)

---

## 1. Commands

### 1.1 `index_documents.py`: index one PDF or DOCX file

```text
python index_documents.py --file PATH --strategy {overlap,sentence,paragraph}
                          [--chunk-size N] [--overlap N]
                          [--on-duplicate {ask,skip,replace,cancel}]
                          [--replace-id UUID]
```

Pipeline: extract, hash, and chunk locally, then check for duplicates
(read-only), then apply the duplicate decision, then embed all chunks with
Gemini, then insert or replace in one database transaction. Skip and cancel
stop before anything is sent to Gemini.

#### Options

| Option | Required | Values | Default | Notes |
|---|---|---|---|---|
| `--file` | yes | path to `.pdf` or `.docx` | none | Extension checked first (case-insensitive); stored as the absolute resolved path. |
| `--strategy` | yes | `overlap`, `sentence`, `paragraph` | none | One active strategy per source path. |
| `--chunk-size` | no | integer > 0 (characters) | `1000` | Characters, not tokens. Chunks over Gemini's 2,048-token limit are rejected, never truncated. |
| `--overlap` | no | integer >= 0 (characters) | `200` for `overlap`, `0` otherwise | Only for `overlap`, and must be smaller than `--chunk-size`. A non-zero value with `sentence`/`paragraph` is rejected. |
| `--on-duplicate` | no | `ask`, `skip`, `replace`, `cancel` | `ask` | See [duplicate actions](#duplicate-actions). |
| `--replace-id` | no | document UUID | none | Only with `--on-duplicate replace`. Selects the target when several stored documents match. |
| `-h`, `--help` | no | | | Prints usage, option help, and the duplicate-policy summary. |

#### When a file counts as a duplicate

A stored document is a duplicate candidate if any of these match:

| Match reason (as printed) | Meaning |
|---|---|
| `same source path` | The same absolute path is already indexed (reindexing). |
| `identical file bytes` | SHA-256 of the raw file is equal. |
| `identical extracted text` | SHA-256 of the normalized extracted text is equal (NFC, LF, whitespace runs collapsed to one space, trimmed; case and punctuation kept). |

No similarity or near-duplicate matching is done.

#### Duplicate actions

Applied only when at least one candidate exists. A new file is always indexed.

| Action | How it is chosen | Database | Gemini called | Output | Exit |
|---|---|---|---|---|---|
| indexed | No candidates | New document row and all chunk rows | yes | Summary, `Status: indexed (new document)` | 0 |
| skip | `--on-duplicate skip`, or `skip` at the prompt | Unchanged | no | `Skipped '<file>': already indexed as <ids>. No changes were made.` | 0 |
| cancel | `--on-duplicate cancel`, `cancel` at the prompt, or end-of-input at the prompt | Unchanged | no | `Cancelled '<file>': no changes were made.` | 1 |
| replace | `--on-duplicate replace` (with optional `--replace-id`), or `replace` at the prompt | Target row updated in place (keeps ID and `created_at`, sets `updated_at`); old chunks deleted, new chunks inserted, all in one transaction | yes | Summary, `Status: replaced existing document` (plus `Previous path` if the record moved) | 0 |
| ask | `--on-duplicate ask` (default) | Depends on the answer | depends | Candidate list, then `Action [skip/replace/cancel]:` | see the row for the answer |

#### Which document `replace` targets

1. If a candidate has the **same source path**, it is the only valid target. A
   `--replace-id` naming a different document is an error.
2. Otherwise, if `--replace-id` is given, it must be one of the candidates.
3. Otherwise, a single candidate is the target.
4. Otherwise (several candidates), the target is ambiguous:
   - Interactive: you are asked `Number of the document to replace`.
   - Non-interactive: error; re-run with `--replace-id`.

Replacing a candidate found only by hash at another path **moves** that record
to the new file's path. The old path is then no longer indexed.

#### The interactive prompt

- Shown only for `--on-duplicate ask` when stdin is a real terminal. On
  Windows a console handle is required, so `< NUL` counts as non-interactive.
- Lists each candidate: number, document ID, match reasons, filename, path,
  strategy and chunk size (plus overlap for `overlap`), chunk count, created
  and updated times.
- An invalid answer re-prompts. End-of-input (EOF) means cancel. Ctrl+C
  exits with code 130.

#### Output on success

Progress lines (`Extracting text from …`, `Generating embeddings for N chunks
with gemini-embedding-001`, `Saving to database`), then a summary: Status,
File, Document ID, Strategy, Chunk size, Overlap (or `n/a`), Chunks,
Embeddings, Elapsed. Document text is never printed. pypdf warnings are
silenced (logger level ERROR).

#### Examples

```powershell
python index_documents.py --file .\docs\example.pdf --strategy paragraph
python index_documents.py --file .\docs\example.pdf --strategy overlap --chunk-size 1000 --overlap 200
python index_documents.py --file .\docs\example.docx --strategy sentence --chunk-size 500
python index_documents.py --file .\docs\example.pdf --strategy paragraph --on-duplicate skip
python index_documents.py --file .\docs\example.pdf --strategy sentence --on-duplicate replace
python index_documents.py --file .\docs\copy.pdf --strategy paragraph --on-duplicate replace --replace-id <UUID>
```

### 1.2 `search.py`: semantic search across all indexed chunks

```text
python search.py --query TEXT [--top-k N] [--filename NAME]
```

Pipeline: validate the arguments, then count the chunks in scope
(read-only). If there are none, print a message and exit 0 without calling
Gemini. Otherwise embed the query with `RETRIEVAL_QUERY` (same
`gemini-embedding-001` model and 768 dimensions as the indexed chunks), then
run an exact cosine-distance nearest-neighbor query in pgvector. Nothing is
written.

#### Options

| Option | Required | Values | Default | Notes |
|---|---|---|---|---|
| `--query` | yes | non-empty text | none | Surrounding whitespace is removed. Sent to Gemini for embedding. Over 2,048 tokens is rejected, never truncated. |
| `--top-k` | no | integer 1-100 | `5` | Maximum number of results. |
| `--filename` | no | stored filename, e.g. `guide.pdf` | none (all documents) | Case-insensitive exact match on the stored filename: no path, wildcards, or partial names. Covers every document with that name. |
| `-h`, `--help` | no | | | Usage, option help, score explanation, and data-flow note. |

#### What is searched and how results are ranked

- Every chunk of every indexed document by default. Each source document has
  one active strategy, so there is one representation per document.
- Only chunks of documents embedded with `gemini-embedding-001` are compared
  (in practice, all of them).
- SQL: `ORDER BY embedding <=> query_vector, chunk id LIMIT top_k`.
  `<=>` is pgvector's cosine distance. The displayed score is
  **cosine similarity = 1 - cosine distance**: higher is closer, 1 is the
  maximum. Chunk ID breaks ties. All values (vector, model, filename, limit)
  are bound parameters.
- Exact search (no ANN index), so the ranking is exact.
- No similarity threshold: results are the nearest chunks, not a guarantee of
  relevance. Compare scores within one query only.

#### Output

```text
3 results for "How do I reset a password?" (top-k 3; searched 10 chunks in 3 documents)

#1  similarity 0.7381  sample.pdf, page 1
    Document 8e21b855-…  |  chunk 1 (id 787)  |  strategy paragraph
+-----------------------------------------------------------------------------+
| Select Forgot password and follow the emailed link within 30 minutes.       |
+-----------------------------------------------------------------------------+
…
Elapsed 0.39 s. Similarity is 1 - cosine distance (higher is closer); results are the nearest chunks, not a guarantee of relevance.
```

For each result: rank, cosine similarity (4 decimals), filename, page (PDF
only), document UUID, chunk index, chunk row ID, split strategy, and the full
chunk text (printed literally; brackets are not treated as markup).

| Situation | Output | Exit |
|---|---|---|
| Results found | As above | 0 |
| No documents indexed | `No documents are indexed yet, so there is nothing to search. Index one first, for example: python index_documents.py --file PATH --strategy paragraph` | 0 |
| `--filename` matches no indexed chunks | `No indexed chunks have the filename '<name>'. Check the spelling, or run without --filename to search all documents.` | 0 |

In both empty cases the query is **not** sent to Gemini.

#### Examples

```powershell
python search.py --query "login issue"
python search.py --query "How do I reset a password?" --top-k 10
python search.py --query "VPN connection failure" --filename troubleshooting.docx
```

#### Known-answer corpus (manual check)

`tests/fixtures/search_corpus/` holds four synthetic policy documents (one
PDF, three DOCX). Indexed with `--strategy paragraph --chunk-size 200`, each
section becomes one chunk (12 in total). The paraphrased queries in
`tests/test_search_live.py` should each rank the expected section first, for
example `"Where can I charge my electric car?"` →
`office_facilities.docx` / `Parking`.

### 1.3 `python -m src.database`: database health check

Connects using `POSTGRES_URL` and prints the PostgreSQL version, the pgvector
extension version, and whether the `documents` and `document_chunks` tables
exist.

| Result | Output | Exit |
|---|---|---|
| Healthy | `Database health: OK` | 0 |
| pgvector missing or tables missing | `pgvector extension: NOT INSTALLED` / `Missing tables: … (apply db/init.sql)`, then `Database health: FAILED` | 1 |
| Configuration or connection error | `Error: <message>` on stderr | 1 |

### 1.4 Database container

```powershell
docker compose up -d        # start PostgreSQL + pgvector (health check: pg_isready)
docker compose stop db      # stop the container, keep data
docker compose start db     # start it again
docker compose down         # remove the container, keep the postgres_data volume
docker compose down -v      # DESTRUCTIVE: also deletes the volume and all indexed data
docker exec -it document-retrieval-db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'   # SQL shell
```

`db/init.sql` runs only when the volume is first created. It is idempotent
and can be re-applied manually (see README).

### 1.5 Tests

```powershell
pytest                                  # unit + integration (integration skips if the DB is unreachable)
pytest -m "not integration"             # unit tests only; no database or Gemini key needed
pytest -m integration                   # database integration tests; needs docker compose up -d
$env:RUN_LIVE_GEMINI_TESTS="1"; pytest -m live_gemini   # real Gemini API calls (uses quota)
$env:RUN_LIVE_GEMINI_TESTS="1"; pytest tests/test_search_live.py -v -s   # known-answer search evaluation (Gemini + DB)
```

Indexing integration tests write only documents under the pytest temporary
directory and delete them afterwards. Search integration tests (and the
known-answer evaluation) run on private temporary copies of the tables, so
they never read or change existing documents.

### 1.6 Test fixtures

```powershell
python tests/fixtures/generate_fixtures.py   # regenerate the synthetic PDF/DOCX fixtures, including tests/fixtures/search_corpus/
```

---

## 2. Exit codes

| Code | Meaning | Commands |
|---|---|---|
| 0 | Indexed, replaced, or skipped / search results printed, or nothing to search (empty index, unknown filename) / health OK | `index_documents.py`, `search.py`, `src.database` |
| 1 | Any expected error (message on stderr, no traceback); a cancelled duplicate run; health check FAILED | `index_documents.py`, `search.py`, `src.database` |
| 2 | Invalid command-line arguments (argparse usage error) | `index_documents.py`, `search.py` |
| 130 | Interrupted with Ctrl+C (an open transaction is rolled back) | `index_documents.py`, `search.py` |

---

## 3. Error handling

### 3.1 Principles

- Every expected failure raises a subclass of `DocumentPipelineError`
  (`src/exceptions.py`). The CLI prints `Error: <message>` to stderr and exits 1,
  without a traceback.
- Messages never contain secrets, environment variable values, connection
  URLs, request headers, or document text. Database driver messages are not
  shown (they can contain row values); only the exception class name is.
- **No partial writes.** Validation, extraction, chunking, duplicate
  resolution, and embedding all happen before any database change. The write
  is a single transaction that rolls back on any error.
- Gemini is never called for skip/cancel, for invalid input, or for files
  without text.

### 3.2 Exception classes

| Exception | Meaning |
|---|---|
| `DocumentPipelineError` | Base class for all expected application errors |
| `ConfigurationError` | A required setting is missing or invalid |
| `DatabaseConnectionError` | PostgreSQL cannot be reached, the connection was lost, or pgvector cannot be registered |
| `DatabaseOperationError` | A query or write failed; the transaction was rolled back |
| `SourceFileNotFoundError` | The input path does not exist or is not a file |
| `UnsupportedFileTypeError` | The extension is not `.pdf` or `.docx` |
| `DocumentExtractionError` | The file is corrupt, encrypted, or unreadable |
| `NoExtractableTextError` | The file was read but contains no usable text |
| `ChunkingValidationError` | Invalid strategy, chunk size, or overlap |
| `EmbeddingError` | Embeddings could not be generated or are invalid |
| `EmbeddingInputTooLongError` | (subclass of `EmbeddingError`) Input exceeds the 2,048-token limit |
| `EmbeddingQuotaExceededError` | (subclass of `EmbeddingError`) Gemini quota used up: daily quota, a long suggested wait, or per-minute waits exhausted. Has `retry_after_seconds`. |
| `DuplicateDocumentError` | A duplicate was found and the requested action cannot be applied safely |
| `DocumentNotFoundError` | A referenced stored document does not exist |
| `SearchValidationError` | Empty query, top-k outside 1-100, or empty filename filter (service API; `search.py` reports these as usage errors, exit 2) |

### 3.3 Error catalogue

"Effect" states what has happened by the time the error is reported.

#### A. Command-line arguments (exit 2, before any work)

| Case | Message (abridged) |
|---|---|
| `--file` or `--strategy` missing | `the following arguments are required: …` |
| Unknown `--strategy` / `--on-duplicate` value | `invalid choice: …` |
| `--chunk-size` not an integer, or <= 0 | `must be an integer` / `must be a positive integer` |
| `--overlap` not an integer, or < 0 | `must be an integer` / `must be a non-negative integer` |
| `--overlap` >= `--chunk-size` (including the default 200 with a size <= 200) | `overlap (X) must be smaller than chunk_size (Y).` |
| Non-zero `--overlap` with `sentence`/`paragraph` | `overlap applies only to the 'overlap' strategy; it cannot be used with '<strategy>'.` |
| `--replace-id` without `--on-duplicate replace` | `--replace-id can only be used with --on-duplicate replace` |
| `--replace-id` not a UUID | `must be a document UUID` |
| `search.py`: `--query` missing | `the following arguments are required: --query` |
| `search.py`: `--query` empty or whitespace | `argument --query: The search query is empty. Provide some text to search for.` |
| `search.py`: `--top-k` not an integer, or outside 1-100 | `argument --top-k: must be an integer from 1 to 100 (got 'x')` |
| `search.py`: `--filename` empty or whitespace | `argument --filename: The filename filter is empty. …` |

Effect: nothing read, nothing sent, nothing written.

#### B. Configuration (exit 1, before reading the file)

| Case | Exception | Message (abridged) |
|---|---|---|
| `GEMINI_API_KEY` missing or empty | `ConfigurationError` | `GEMINI_API_KEY is not set. Copy .env.example to .env and set GEMINI_API_KEY.` |
| `GEMINI_API_KEY` still `replace_me` | `ConfigurationError` | `… still contains the placeholder value from .env.example …` |
| `POSTGRES_URL` missing, empty, or placeholder | `ConfigurationError` | Same patterns as above |
| `POSTGRES_URL` not `postgresql://` / no host | `ConfigurationError` | `POSTGRES_URL must be a URL of the form postgresql://USER:PASSWORD@HOST:PORT/DATABASE.` |
| Embedder model/dimensions differ from `gemini-embedding-001`/768 (programming error) | `ConfigurationError` | `The embedder must use gemini-embedding-001 with 768 dimensions …` |

Values are never echoed. Environment variables take precedence over `.env`.

#### C. Database connection (exit 1)

| Case | Exception | Message (abridged) |
|---|---|---|
| Database not running, wrong host/port/credentials | `DatabaseConnectionError` | `Could not connect to PostgreSQL. Check that the database is running (docker compose up -d) and that the host, port, and credentials in POSTGRES_URL are correct.` |
| pgvector extension missing | `DatabaseConnectionError` | `Could not register the pgvector type. Check that the vector extension is installed (apply db/init.sql).` |
| Connection lost during a query or write | `DatabaseConnectionError` | `Could not <action>: the database connection failed (<Class>). No changes were made.` |
| Health check query fails (`src.database`) | `DatabaseConnectionError` | `Database health check query failed (<Class>).` |

The connect timeout is 5 seconds. The driver error is suppressed, not chained.

#### D. Input file and extraction (exit 1, before any Gemini call or write)

| Case | Exception | Message (abridged) |
|---|---|---|
| Extension not `.pdf`/`.docx` (checked before opening) | `UnsupportedFileTypeError` | `Unsupported file type .txt for 'x.txt'. Supported types: .pdf, .docx.` |
| Path missing or a directory | `SourceFileNotFoundError` | `File not found: <path>` |
| Password-protected PDF | `DocumentExtractionError` | `'<file>' is password-protected and cannot be read.` |
| Corrupt or unreadable PDF | `DocumentExtractionError` | `Could not read PDF '<file>': the file appears to be corrupt or unreadable (<Class>).` |
| Corrupt or unreadable DOCX | `DocumentExtractionError` | `Could not read DOCX '<file>': … (<Class>).` |
| File unreadable while hashing (permissions, removed) | `DocumentExtractionError` | `Could not read '<file>' (<Class>).` |
| PDF with no text (scanned or image-only) | `NoExtractableTextError` | `'<file>' contains no extractable text. It may be a scanned or image-only PDF; OCR is not supported.` |
| DOCX with no text | `NoExtractableTextError` | `'<file>' contains no extractable text.` |
| Text produced no chunks (defensive) | `NoExtractableTextError` | `'<file>' produced no text chunks.` |

Not an error: if pypdf's layout extraction fails on one page, that page falls
back to plain-mode extraction.

#### E. Duplicate resolution (exit 1, before any Gemini call or write)

| Case | Exception | Message (abridged) |
|---|---|---|
| `ask` with a duplicate found and no interactive terminal | `DuplicateDocumentError` | `'<file>' matches N indexed document(s) and --on-duplicate is 'ask', but there is no interactive terminal to ask in. Re-run with --on-duplicate skip, replace, or cancel.` |
| `replace` with several candidates and no `--replace-id` | `DuplicateDocumentError` | `N existing documents match this file (<ids>). Choose the one to replace with --replace-id.` |
| `--replace-id` is not one of the candidates | `DuplicateDocumentError` | `Document <id> is not one of the duplicate candidates: <ids>.` |
| `--replace-id` differs from the same-path document | `DuplicateDocumentError` | `This file's path is already indexed as document <id>; only that document can be replaced by this file.` |
| `--replace-id` given but nothing matches the file | `DuplicateDocumentError` | `Document <id> does not match '<file>' by source path or content; nothing was replaced.` |
| Replacement ID with a non-replace policy (service API; the CLI rejects this at stage A) | `DuplicateDocumentError` | `A replacement document ID requires the 'replace' policy.` |
| End-of-input at the prompt | (none) | Treated as `cancel`, exit 1 |

#### F. Embedding with Gemini (exit 1, before any write)

Inputs are validated before the first request:

| Case | Exception | Message (abridged) |
|---|---|---|
| Empty or whitespace-only chunk (defensive) | `EmbeddingError` | `Chunk at index i is empty; empty text cannot be embedded.` |
| Chunk over 2,048 tokens | `EmbeddingInputTooLongError` | `Chunk at index i has N tokens, above the 2,048-token input limit of gemini-embedding-001. Text is never truncated; use a smaller chunk size (or a shorter query).` |
| Token count missing from the API response | `EmbeddingError` | `Could not count tokens: Gemini returned no token count.` |

API failures. The format is `Could not <generate embeddings|count tokens>: Gemini API error (<code> <status>[, <reason>]): <hint>`:

| Case | Retried? | Hint |
|---|---|---|
| 401/403, or reason `API_KEY_INVALID`/`API_KEY_EXPIRED`/`PERMISSION_DENIED` | no | `authentication failed. Check that GEMINI_API_KEY is a valid Gemini API key.` |
| 408/500/502/503/504 | yes (SDK) | `the Gemini service is unavailable or timed out after retries. Try again later.` |
| Other 4xx (invalid request) | no | `the request was rejected.` |
| Network or transport error, unexpected SDK failure | yes for connection errors/timeouts | `Could not <action>: the request to the Gemini API failed (<Class>). Check your internet connection and try again.` |

Retry policy for transient errors (SDK `HttpRetryOptions`): 5 attempts in
total, backoff of about 4, 8, 16, 32 seconds (capped at 60) plus up to 1 second
of jitter. The request timeout is 60 seconds.

Rate limits (HTTP 429) are handled by `GeminiEmbedder`, using the quota
details in the response. All end in `EmbeddingQuotaExceededError` (a subclass
of `EmbeddingError`), exit 1:

| Case | Behaviour | Message (abridged) |
|---|---|---|
| Daily quota used up (`…PerDay…` quota ID) | Fails at once, no retry | `… (429 RESOURCE_EXHAUSTED): the daily quota (1,000 requests per day) is used up. Every chunk and every search query counts as one request. Retrying now cannot succeed; the API asks to wait about 19 h 17 min (around 09:59 local time). Check your quota at https://ai.dev/rate-limit.` |
| Per-minute limit (`…PerMinute…`) | Waits the API's `retryDelay` + 1 s (30 s if none given) and resends the same batch, up to 5 times. Each wait is printed: `Gemini per-minute rate limit (100 requests per minute) reached; waiting 18 s before retrying (wait 1 of 5)...` | After 5 waits: `… the per-minute rate limit (100 requests per minute) was still exceeded after waiting 5 times. Wait a minute and try again; a larger chunk size means fewer requests. …` |
| Suggested wait above 120 s | Fails at once | `… the rate limit is exceeded; the API asks to wait about N min. …` |

`search.py` prints wait messages on stderr, keeping stdout for results.

Response validation (any failure rejects the whole document):

| Case | Message (abridged) |
|---|---|
| Wrong number of vectors | `Gemini returned X embeddings for Y inputs.` |
| Missing or empty values | `Gemini returned no embedding values for input i.` |
| Wrong dimension | `Gemini returned a N-dimensional embedding for input i; expected 768.` |
| NaN, infinite, or non-numeric value | `Gemini returned non-numeric or non-finite values for input i.` |
| All-zero vector | `Gemini returned an all-zero embedding for input i.` |
| Service-level guard (count) | `Expected X embeddings but received Y; nothing was stored.` |
| Service-level guard (dimension or finite values) | `Embedding for chunk i is invalid (expected 768 finite values); nothing was stored.` |

Embedding is all-or-nothing: if a later batch fails, earlier vectors are
discarded. Effect: no database change.

#### G. Database write (exit 1, transaction rolled back)

The `<action>` in messages is `look up existing documents`, `save '<file>'`,
or `replace document <id>`.

| Case | Exception | Message (abridged) |
|---|---|---|
| Same source path inserted concurrently (UNIQUE violation) | `DatabaseOperationError` | `Could not <action>: a document with the same source path or chunk index already exists (it may have been saved concurrently). The transaction was rolled back; no changes were made.` |
| Any other SQL error (CHECK violation, read-only database, …) | `DatabaseOperationError` | `Could not <action>: database error (<Class>). The transaction was rolled back; no changes were made.` |
| Replace target deleted between lookup and write | `DocumentNotFoundError` | `Document <id> no longer exists; nothing was replaced.` |
| Connection lost | `DatabaseConnectionError` | See stage C |

Effect: for a new document, no row and no chunks. For a replace, the previous
document row and all its chunks are unchanged. The quota spent on embeddings
is lost.

#### H. Interruption

| Case | Output | Exit |
|---|---|---|
| `index_documents.py`: Ctrl+C at any point (including at the prompt) | `Interrupted. Any unfinished database transaction was rolled back.` | 130 |
| `search.py`: Ctrl+C at any point | `Interrupted.` | 130 |

#### I. Search (`search.py`, exit 1; nothing is written)

Stages B (configuration) and C (database connection) apply unchanged.
Argument errors are in stage A.

| Case | Exception | Message (abridged) |
|---|---|---|
| Query over 2,048 tokens | `EmbeddingInputTooLongError` | `Search query has N tokens, above the 2,048-token input limit of gemini-embedding-001. Text is never truncated; use a smaller chunk size (or a shorter query).` |
| Gemini API failure while embedding the query | `EmbeddingError` | Same formats and retry policy as stage F (`Could not generate embeddings: Gemini API error (…)`) |
| Invalid query vector from Gemini | `EmbeddingError` | Stage F response-validation messages, or the service guard `The query embedding is invalid (expected 768 finite values); nothing was searched.` |
| Count or search query fails | `DatabaseOperationError` | `Could not count indexed chunks: database error (<Class>). …` / `Could not search indexed chunks: database error (<Class>). …` |
| Connection lost during the count or search | `DatabaseConnectionError` | `Could not count indexed chunks: the database connection failed (<Class>). No changes were made.` (or `search indexed chunks`) |
| Embedder with another model or size (programming error) | `ConfigurationError` | `The embedder must use gemini-embedding-001 with 768 dimensions …` |

Not errors (exit 0, helpful message, no Gemini call): no documents indexed;
`--filename` matches no chunks. See [1.2](#12-searchpy-semantic-search-across-all-indexed-chunks).

### 3.4 Internal guards (programming errors)

These indicate a bug in calling code, not a user error. They are not caught
by the CLI and show a traceback.

| Guard | Exception |
|---|---|
| `PostgresDocumentRepository` given a non-autocommit connection | `ValueError` |
| `GeminiEmbedder(batch_size=…)` outside 1-100 | `ValueError` |
| `embed_documents("a single string")` | `TypeError` |
| Non-string input to the embedder | `EmbeddingError` (`… must be text`) |

---

## 4. Planned commands (not implemented yet)

From `docs/PROJECT_SPEC.md`. Move each entry into section 1, with its errors in
section 3, when its milestone is implemented.

| Milestone | Command | Planned actions |
|---|---|---|
| M5 | `manage_documents.py --list` | List ID, filename, path, strategy, chunk count, timestamps. |
| M5 | `manage_documents.py --delete UUID [--yes]` | Delete a document and its chunks (cascade) after confirmation; `--yes` skips the prompt. Planned error: unknown ID (not found). |
| M5 | `index_documents.py --folder DIR [--recursive] [--interactive]` | Batch indexing; per-file success/skipped/failed; one failure does not stop the batch. |
