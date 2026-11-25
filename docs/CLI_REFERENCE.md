# CLI Reference and Error Handling

Running notes on every command action and every handled error case. Update
this file whenever a milestone adds a command, an option, or an error path.

**Last updated:** Milestone 5 (document management, folder indexing, and terminal UX).

Contents:

1. [Commands](#1-commands)
2. [Exit codes](#2-exit-codes)
3. [Error handling](#3-error-handling)
4. [Planned commands](#4-planned-commands)

---

## 1. Commands

### 1.1 `index_documents.py --file`: index one PDF or DOCX file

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
| `--file` | yes (or `--folder`, see [1.2](#12-index_documentspy---folder-index-every-pdfdocx-file-in-a-folder)) | path to `.pdf` or `.docx` | none | Extension checked first (case-insensitive); stored as the absolute resolved path. `--file` and `--folder` are mutually exclusive. |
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

### 1.2 `index_documents.py --folder`: index every PDF/DOCX file in a folder

```text
python index_documents.py --folder DIR --strategy {overlap,sentence,paragraph}
                          [--recursive] [--chunk-size N] [--overlap N]
                          [--on-duplicate {ask,skip,replace,cancel}]
python index_documents.py --folder DIR --interactive [--recursive]
                          [--strategy S] [--chunk-size N] [--overlap N]
                          [--on-duplicate {ask,skip,replace,cancel}]
```

Pipeline: scan the folder (locally), print what was found, then index each
selected file with **the same indexing service and duplicate handling as
`--file`** (`IndexingService.index_file`), one file at a time, each in its own
database transaction. All files share one strategy and one set of chunk
settings.

#### Options (in addition to 1.1)

| Option | Required | Default | Notes |
|---|---|---|---|
| `--folder` | yes (instead of `--file`) | none | The folder to scan. Stored paths are absolute and resolved. |
| `--recursive` | no | off (top level only) | Also scan subfolders. Symbolic links to folders are not followed. Only with `--folder`. |
| `--interactive` | no | off | Choose files, strategy, and chunk settings at prompts. Only with `--folder`; needs an interactive terminal. `--strategy` becomes optional; `--strategy`, `--chunk-size`, and `--overlap` act as prompt defaults (and are still validated when given). |
| `--replace-id` | not allowed | | Usage error with `--folder`: one replacement target cannot apply to a batch. |

#### Discovery

- Only regular files ending in `.pdf` or `.docx` (any letter case) are
  indexed. Every other regular file is counted as **ignored** and reported.
  A folder named like a document (`x.pdf/`) is a folder, not a document.
- Files are processed in a stable order: by path relative to the folder,
  case-insensitive (`A.docx`, `b.pdf`, `sub/c.docx`).
- A subfolder that cannot be listed is skipped with a warning; the folder
  itself must be listable.
- If no PDF/DOCX files are found, a message is printed and the command exits
  0 without connecting to the database or Gemini.

#### Per-file processing

| Outcome | Cause | Effect on the batch |
|---|---|---|
| succeeded | Indexed as a new document, or replaced one (`replace` policy or answer) | Continues |
| skipped | `--on-duplicate skip`, or `skip` at the prompt | Continues; the file is not sent to Gemini |
| failed | Any expected error for that file: unsupported/corrupt/empty file, duplicate needing an answer without a terminal, ambiguous replace target, Gemini error (including quota), database error | Continues with the next file. The failed file changes nothing (its transaction is rolled back). |
| cancelled | `--on-duplicate cancel` on a duplicate, `cancel` at the prompt, or end-of-input at the prompt | **Stops the batch.** Files already processed stay stored; the remaining files are listed as *not processed*. |
| interrupted | Ctrl+C | Stops the batch; the summary is still printed. The file in progress has its unfinished transaction rolled back. |

With `--on-duplicate ask` (the default) and an interactive terminal, the
duplicate prompt from 1.1 is shown for each duplicate file. Without a
terminal, each duplicate file fails with the instruction to choose an explicit
policy; new files are still indexed. Two files in the same batch with equal
content are duplicates of each other: the second one meets the first one's
stored record and the policy applies.

#### Interactive mode (`--interactive`)

1. A numbered table of the discovered files (relative path, type, size).
2. `Files to index (numbers like 1,3,5-7, or 'all') (all):` numbers and
   inclusive ranges separated by commas or spaces; `all` or `*` selects every
   file. Invalid input (out of range, backwards range, text) is explained and
   asked again.
3. `Chunking strategy [overlap/sentence/paragraph]`, `Chunk size in
   characters (1000)`, and for `overlap` only `Overlap in characters (200)`.
   Invalid combinations (for example overlap >= chunk size) are explained and
   all three are asked again.
4. `Index N of M files with <settings>? Chunk text is sent to Google's Gemini
   API for embedding [y/n] (y):` answering `n` (or end-of-input at any of
   these prompts) prints `Cancelled: no files were indexed.` and exits 1.

#### Output

```text
Found 2 PDF/DOCX files in C:\...\docs (top level only); ignored 1 other file.
Indexing 2 files with paragraph, size 1000.

[1/2] broken.pdf
    Extracting text from broken.pdf...
    failed: Could not read PDF 'broken.pdf': the file appears to be corrupt or unreadable (PdfStreamError).
[2/2] guide.docx
    Extracting text from guide.docx...
    Generating embeddings for 3 chunks with gemini-embedding-001...
    Saving to database...
    indexed: 3 chunks, document 8e21b855-... (1.84 s)

Batch summary
(table: #, File, Status, Chunks, Time, Details)
Succeeded  1 (1 indexed, 0 replaced)
Skipped    0
Failed     1
Ignored    1 (not PDF/DOCX)
Elapsed    1.86 s
```

The per-file table repeats each failure's message and each skip's existing
document IDs. A `Not processed` total appears after a cancel or Ctrl+C.
Progress lines (and Gemini rate-limit waits) are indented under the file
they belong to. Document text is never printed.

#### Examples

```powershell
python index_documents.py --folder .\docs --strategy paragraph
python index_documents.py --folder .\docs --recursive --strategy overlap --chunk-size 1000 --overlap 200
python index_documents.py --folder .\docs --strategy sentence --on-duplicate skip
python index_documents.py --folder .\docs --interactive
python index_documents.py --folder .\docs --recursive --interactive --strategy overlap --chunk-size 800
```

### 1.3 `manage_documents.py`: list or delete indexed documents

```text
python manage_documents.py --list
python manage_documents.py --delete UUID [--yes]
```

Nothing is sent to Gemini. `--list` and `--delete` are mutually exclusive and
one of them is required.

#### `--list`

Prints one row per document, ordered by filename (case-insensitive), then
source path:

| Column | Content |
|---|---|
| Document (filename, path, ID) | Filename, absolute source path (wraps when long), document UUID (never split) |
| Strategy | Strategy, chunk size, and (for `overlap`) overlap, one per line |
| Chunks | Number of stored chunks |
| Created / Updated | Creation and last replacement time, local time to the minute |

Followed by the totals, e.g. `1 document, 241 chunks.` The table fits an
80-column terminal without cropping. With no documents:
`No documents are indexed yet. Index one with, for example: python index_documents.py --file PATH --strategy paragraph` (exit 0).

#### `--delete UUID [--yes]`

1. Looks up the document (unknown ID: error, exit 1, nothing deleted).
2. Without `--yes`: shows the document (ID, file, path, strategy, chunk count,
   timestamps) and asks `Delete this document and its N chunks? [y/n] (n):`.
   The default is **no**; `n` or end-of-input prints `Cancelled: nothing was
   deleted.` (exit 1). Without an interactive terminal, nothing is deleted and
   the command tells you to re-run with `--yes` (exit 1); it never waits for
   input.
3. Deletes the document row in one transaction (the row is locked first, so
   the reported chunk count is what is deleted). Its chunks are deleted by the
   `ON DELETE CASCADE` foreign key. Prints
   `Deleted document <UUID> ('<file>') and its N chunks.` (exit 0).

Individual chunk deletion and delete-all are not supported.

#### Examples

```powershell
python manage_documents.py --list
python manage_documents.py --delete 83d1538c-a7a7-4411-b99f-87f57490f72e
python manage_documents.py --delete 83d1538c-a7a7-4411-b99f-87f57490f72e --yes
```

### 1.4 `search.py`: semantic search across all indexed chunks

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

### 1.5 `python -m src.database`: database health check

Connects using `POSTGRES_URL` and prints the PostgreSQL version, the pgvector
extension version, and whether the `documents` and `document_chunks` tables
exist.

| Result | Output | Exit |
|---|---|---|
| Healthy | `Database health: OK` | 0 |
| pgvector missing or tables missing | `pgvector extension: NOT INSTALLED` / `Missing tables: … (apply db/init.sql)`, then `Database health: FAILED` | 1 |
| Configuration or connection error | `Error: <message>` on stderr | 1 |

### 1.6 Database container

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

### 1.7 Tests

```powershell
pytest                                  # unit + integration (integration skips if the DB is unreachable)
pytest -m "not integration"             # unit tests only; no database or Gemini key needed
pytest -m integration                   # database integration tests; needs docker compose up -d
$env:RUN_LIVE_GEMINI_TESTS="1"; pytest -m live_gemini   # real Gemini API calls (uses quota)
$env:RUN_LIVE_GEMINI_TESTS="1"; pytest tests/test_search_live.py -v -s   # known-answer search evaluation (Gemini + DB)
```

Indexing, folder-indexing, and deletion integration tests write only
documents under the pytest temporary directory and delete them afterwards.
Search and document-listing integration tests (and the known-answer
evaluation) run on private temporary copies of the tables, so they never read
or change existing documents.

### 1.8 Test fixtures

```powershell
python tests/fixtures/generate_fixtures.py   # regenerate the synthetic PDF/DOCX fixtures, including tests/fixtures/search_corpus/
```

---

## 2. Exit codes

| Code | Meaning | Commands |
|---|---|---|
| 0 | Indexed, replaced, or skipped / folder batch with no failed file (also when every file was skipped, or no PDF/DOCX file was found) / search results printed, or nothing to search (empty index, unknown filename) / documents listed (even none) / document deleted / health OK | all |
| 1 | Any expected error (message on stderr, no traceback); a cancelled duplicate run; a folder batch with at least one failed file, or one that was cancelled (duplicate `cancel`, or declined at the interactive confirmation); `--interactive` without a terminal; deletion declined, not confirmable (no terminal and no `--yes`), or unknown document ID; health check FAILED | all |
| 2 | Invalid command-line arguments (argparse usage error) | `index_documents.py`, `search.py`, `manage_documents.py` |
| 130 | Interrupted with Ctrl+C (an open transaction is rolled back; a folder batch still prints its summary) | `index_documents.py`, `search.py`, `manage_documents.py` |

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
| `SourceFileNotFoundError` | The input file does not exist or is not a file; or the `--folder` path does not exist, is not a folder, or cannot be listed |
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
| Neither `--file` nor `--folder` | `one of the arguments --file --folder is required` |
| Both `--file` and `--folder` | `argument --folder: not allowed with argument --file` |
| `--strategy` missing (without `--folder --interactive`) | `the following arguments are required: --strategy (or use --folder with --interactive to choose it at a prompt)` |
| `--recursive` or `--interactive` without `--folder` | `--recursive can only be used with --folder` / `--interactive can only be used with --folder` |
| `--replace-id` with `--folder` | `--replace-id can only be used with --file` |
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
| `manage_documents.py`: neither or both of `--list`/`--delete` | `one of the arguments --list --delete is required` / `… not allowed with argument …` |
| `manage_documents.py`: `--delete` value not a UUID | `argument --delete: must be a document UUID (got 'x')` |
| `manage_documents.py`: `--yes` without `--delete` | `--yes can only be used with --delete` |

In interactive folder mode, `--chunk-size`/`--overlap` without `--strategy`
are only prompt defaults; they are validated after the strategy is chosen.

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
`--filename` matches no chunks. See [1.4](#14-searchpy-semantic-search-across-all-indexed-chunks).

#### J. Folder indexing (`index_documents.py --folder`)

Before any file is processed (exit 1; nothing sent, nothing written):

| Case | Exception | Message (abridged) |
|---|---|---|
| Folder does not exist | `SourceFileNotFoundError` | `Folder not found: <path>` |
| Path is a file | `SourceFileNotFoundError` | `Not a folder: <path>. Use --file to index a single file.` |
| Folder cannot be listed (permissions) | `SourceFileNotFoundError` | `Could not list folder <path> (<Class>).` |
| `--interactive` without an interactive terminal | (none) | `--interactive needs an interactive terminal to ask in. Run without --interactive and give --strategy instead.` |
| Configuration or database connection error | stages B and C | Same messages; reported after the scan, before any file |

Not errors: no PDF/DOCX files found (message, exit 0, no database or Gemini
connection); an unreadable subfolder (warning, skipped).

Per file: every error of stages D (input/extraction), E (duplicates), F
(Gemini), and G (database write) fails **only that file**. It is printed as
`failed: <message>` under the file, repeated in the summary table, and
counted in `Failed`. The batch continues; the exit code is 1 if any file
failed. A failed file never leaves partial rows (its transaction is rolled
back). A Gemini quota error fails the current file; the next file is still
attempted (a per-minute limit has usually reset by then; a used-up daily
quota fails each remaining file quickly).

| Case | Output | Exit |
|---|---|---|
| Duplicate `cancel` (policy, answer, or end-of-input at the prompt) | `cancelled: no changes were made; stopping the batch`, then summary and `Batch cancelled: the remaining N files were not processed.` | 1 |
| Declined (or end-of-input) at an interactive selection prompt | `Cancelled: no files were indexed.` | 1 |
| Ctrl+C during the batch | Summary, then `Interrupted during '<file>': any unfinished database transaction was rolled back.` | 130 |

#### K. Document management (`manage_documents.py`; nothing sent to Gemini)

Stages B (`POSTGRES_URL`) and C (database connection) apply unchanged.

| Case | Exception | Message (abridged) | Exit |
|---|---|---|---|
| `--delete` with an unknown ID (including deleted concurrently before the delete) | `DocumentNotFoundError` | `No indexed document has the ID <UUID>. Run manage_documents.py --list to see document IDs.` | 1 |
| `--delete` without `--yes` and without an interactive terminal | (none) | `Deleting document <UUID> needs confirmation, but there is no interactive terminal to ask in. Nothing was deleted. Re-run with --yes to delete without a prompt.` | 1 |
| Confirmation answered `n`, or end-of-input | (none) | `Cancelled: nothing was deleted.` | 1 |
| List query fails | `DatabaseOperationError` | `Could not list indexed documents: database error (<Class>). …` | 1 |
| Delete fails | `DatabaseOperationError` | `Could not delete document <UUID>: database error (<Class>). The transaction was rolled back; no changes were made.` | 1 |
| Connection lost | `DatabaseConnectionError` | `Could not <list indexed documents / look up document <UUID> / delete document <UUID>>: the database connection failed (<Class>). No changes were made.` | 1 |
| Ctrl+C | (none) | `Interrupted. Nothing was deleted unless the deletion had completed.` | 130 |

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

## 4. Planned commands

None. Every command in `docs/PROJECT_SPEC.md` section 4 is implemented
(Milestone 5 added folder indexing and `manage_documents.py`). Milestone 6
hardens and documents them without adding commands.
