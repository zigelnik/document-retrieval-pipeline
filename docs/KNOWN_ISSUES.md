# Known Issues and Limitations

This file tracks known issues in the current implementation: deliberate
design decisions, accepted limitations, and items deferred to a later
milestone. It is updated as milestones are completed.

**Last updated:** Milestone 4 (semantic search).

## Status key

| Status | Meaning |
|---|---|
| **Intended** | Deliberate behavior required or allowed by `PROJECT_SPEC.md`, or a conscious trade-off. Not planned to change in the MVP. |
| **Limitation** | Not intended. Accepted for the MVP because a fix would add complexity or a dependency. Candidate for future improvement. |
| **Deferred** | Not done yet; scheduled for the milestone shown. |
| **Resolved** | Was a defect; fixed. Kept here for history. |

---

## Extraction (`src/extractors.py`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| EXT-1 | **Multi-column PDFs may interleave columns.** PDFs are read with pypdf's layout mode, which places text by position, so the lines of two side-by-side columns can be merged. | Garbled sentence order in chunks for multi-column layouts (papers, newsletters). | Limitation |
| EXT-2 | **PDF paragraphs are detected only by vertical gaps.** Layout mode turns extra vertical space into blank lines. PDFs that separate paragraphs only by indentation produce one "paragraph" per page. | The `paragraph` strategy then splits at sentence boundaries, like `sentence`. | Limitation |
| EXT-3 | **Every page break is treated as a paragraph break.** Pages are joined with a blank line. | A paragraph that continues across pages becomes two paragraphs. This is what keeps each chunk's starting page number accurate. | Intended |
| EXT-4 | **No OCR.** Scanned or image-only PDFs raise `NoExtractableTextError`. | Such files cannot be indexed. | Intended (spec) |
| EXT-5 | **Password-protected PDFs are rejected.** Only PDFs that open with an empty password are read. | Encrypted files cannot be indexed. | Intended |
| EXT-6 | **DOCX extraction reads body paragraphs and tables only.** Headers, footers, footnotes, endnotes, comments, text boxes, content controls, images, and charts are skipped. | Text placed in text boxes or content controls is silently missing. | Intended (spec scope); the text-box/content-control loss is a Limitation |
| EXT-7 | **A vertically merged DOCX cell's value appears only in its first row.** Each underlying cell is emitted once, so `Laptops` spanning three rows becomes `Laptops \| Windows`, then `macOS`, then `Linux`. | Later rows lose the context of the merged cell. | Limitation |
| EXT-8 | **DOCX tables are flattened to text,** one line per row with cells joined by ` \| `. | Column headers are not repeated per row, so a chunk holding later rows lacks them. | Intended |
| EXT-9 | **DOCX chunks have no page number** (`page_number` is `NULL`). | No page provenance for DOCX search results. | Intended (spec) |
| EXT-10 | **pypdf may log warnings** (to stderr) for slightly malformed PDFs that still extract. | Noisy terminal output. | Resolved (M3): `index_documents.py` sets the `pypdf` logger to ERROR; unreadable files still fail with an extraction error. Library code used directly (tests, `python -c`) still logs warnings. |
| EXT-11 | **Any unexpected exception from pypdf or python-docx is reported as a corrupt/unreadable file.** | A library bug would look like a bad file. The original exception is chained for debugging. | Intended |
| EXT-12 | **Layout-mode extraction is slower than plain mode.** | Slower indexing of large PDFs; insignificant at the target scale. | Intended |

## Text normalization (`src/text_normalization.py`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| NORM-1 | **Words hyphenated across PDF lines are not rejoined** (`pass-` / `word`). | The split word is kept as two tokens, which slightly hurts embedding quality. | Intended (cleaning is deliberately conservative) |
| NORM-2 | **Invisible characters other than the BOM are kept** (soft hyphen, zero-width space/joiner, direction marks). | Rare odd tokens; removing them could damage RTL or emoji text. | Intended |
| NORM-3 | **Content-hash normalization is separate from chunking normalization.** `duplicate_detector.normalize_for_content_hash` (NFC, LF line endings, every whitespace run including newlines collapsed to one space, stripped) is applied on top of `clean_text`, so paragraph structure does not affect the content hash. | Two files whose text differs only in line/paragraph breaks are content duplicates. | Intended (spec section 8) |

## Chunking (`src/chunking.py`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| CHK-1 | **Sizes are measured in characters, not tokens, and `chunk_size` has no upper limit.** | A very large `chunk_size` can produce chunks above Gemini's 2,048-token input limit. Since M2 such chunks are rejected before embedding (never truncated); see EMB-1. | Intended |
| CHK-2 | **The `overlap` strategy cuts through sentences.** Windows are aligned only to word boundaries. | Chunks start and end mid-sentence. | Intended (spec) |
| CHK-3 | **Actual overlap can be slightly smaller than requested.** The next window's start moves forward to the start of a word, so overlap is at most the requested value. A single token longer than `chunk_size` keeps the exact overlap mid-token. | Overlap may be a few characters short. | Intended |
| CHK-4 | **The sentence splitter is a rule-based heuristic (English-oriented).** Confirmed misses: `Plan B. Next` is not split (treated as an initial); a sentence starting with a lower-case word (`iOS is ...`) is not split; a line without ending punctuation followed by a single newline merges into the next sentence; ambiguous abbreviations (`No.`, `St.`) never end a sentence. | Occasional sentences merged in one unit; sentence chunks may be slightly larger or less clean. Chunk size limits are still enforced. | Limitation |
| CHK-5 | **Heading detection is a heuristic:** any single line of at most 100 characters without `. ! ? … , ;` at the end counts as heading-like. | A short unpunctuated line (for example a list item) may be moved forward to the next chunk. Harmless to ordering and coverage. | Limitation |
| CHK-6 | **A heading stays at the end of a chunk when it cannot fit together with the next unit** (for example, a 19-character heading plus a 142-character paragraph with `chunk_size=160`). | Some chunks still end with the next section's title. Moving it would produce a heading-only chunk, which retrieves worse. | Intended |
| CHK-7 | **Pieces of an oversized sentence stand alone.** A sentence longer than `chunk_size` is split at word boundaries, and its last piece may be short. | Occasional small chunks. | Limitation |
| CHK-8 | **With `paragraph`, the last sentences of an oversized paragraph may be packed together with the next paragraph.** | One chunk can hold the end of one paragraph and the start of the next. Boundaries still fall on sentence or paragraph ends. | Intended |
| CHK-9 | **`sentence` and `paragraph` reject any overlap other than 0.** | `index_documents.py` defaults `--overlap` to 200 only for `overlap` and to 0 otherwise; an explicit non-zero `--overlap` with `sentence`/`paragraph` is rejected with a usage error. | Intended (spec) |

## Embeddings (`src/embeddings.py`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| EMB-1 | **Over-limit input is rejected, not re-split.** A chunk or query above 2,048 tokens raises `EmbeddingInputTooLongError` before any embedding request. | One oversized chunk fails the whole document; the user must choose a smaller chunk size. The Gemini Developer API itself would silently truncate such input (verified live), so it is never sent. | Intended (spec: reject or split) |
| EMB-2 | **The token check relies on a local upper bound.** Text whose UTF-8 byte length (also measured after NFKC normalization) plus a margin of 8 fits within 2,048 is accepted without a `countTokens` request; only longer text is counted by the API, one request per text, because `countTokens` returns a single total for a list. The bound assumes the tokenizer emits at most one token per UTF-8 byte, which held for every sample measured but is not a documented guarantee. | Typical 1,000-character chunks need no extra request. Non-Latin text (3 bytes per character) reaches the API count sooner. | Limitation |
| EMB-3 | **`countTokens` includes about one request-overhead token, compared with the limit as-is.** | Text of exactly 2,048 content tokens is rejected. Conservative by one token. | Intended |
| EMB-4 | **Retries use the SDK's `HttpRetryOptions`:** 5 attempts with about 4, 8, 16, 32 seconds of backoff plus jitter, only for HTTP 408/429/5xx and connection errors/timeouts. The API's suggested `retryDelay` is not read. | A run blocked by rate limits waits about a minute before failing. On the free tier, a 100-text batch hit a per-minute 429 during development and succeeded shortly after. | Limitation |
| EMB-5 | **`embed_documents` is all-or-nothing.** If a later batch fails, the earlier batches' vectors are discarded. | API quota already used for those batches is wasted, but no partial result can reach the database. | Intended (spec) |
| EMB-6 | **Vectors are not L2-normalized.** At 768 dimensions `gemini-embedding-001` returns non-unit vectors (an observed norm was about 0.58). | None for cosine distance, which ignores length. Inner-product search would need normalization. | Intended |
| EMB-7 | **The optional `title` field for `RETRIEVAL_DOCUMENT` is not sent.** | The filename is not used as embedding context; possible small retrieval-quality gain left unused. | Intended (MVP scope) |
| EMB-8 | **Live API tests are opt-in** (`RUN_LIVE_GEMINI_TESTS=1 pytest -m live_gemini`). | A default test run does not exercise the real API. | Intended (unit tests must not use the network) |

## Persistence and indexing (`src/database.py`, `src/duplicate_detector.py`, `src/indexing_service.py`, `index_documents.py`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| IDX-1 | **When the file's source path is already indexed, only that document can be replaced.** Other documents that match by hash at other paths are listed in the prompt but left in place. | The same content can remain indexed at another path. A path never gets a second representation. | Intended |
| IDX-2 | **Replacing a document matched only by hash at another path moves it.** The record keeps its ID and `created_at` but takes the new path, filename, hashes, and settings; the old path is no longer indexed. | No "keep both" option (spec section 4). | Intended (spec) |
| IDX-3 | **`--on-duplicate ask` fails only when a duplicate is actually found** and there is no interactive terminal; new files index normally. On Windows, stdin must be a real console: `< NUL` counts as non-interactive (verified), and Git Bash's mintty without `winpty` is expected to as well (it exposes pipes, not a console; not verified). | Scripts and mintty users must pass an explicit `--on-duplicate`. The run never hangs. | Intended / Limitation (mintty) |
| IDX-4 | **There is no "unchanged, nothing to do" shortcut.** Re-running an identical file with identical settings is still a duplicate, and the selected policy applies; `replace` re-embeds every chunk. | Quota is spent if the user chooses replace without need. | Intended (acceptance criterion: apply the selected policy) |
| IDX-5 | **The file is read twice:** once to extract text, once to hash its bytes. | If the file changes between the two reads, `file_hash` may not match the stored text. Unlikely for a local single-user tool. | Limitation |
| IDX-6 | **Duplicate lookup and the write are separate transactions.** A replace target is locked (`SELECT ... FOR UPDATE`) and re-checked; a concurrent insert of the same path fails on the `source_path` UNIQUE constraint and is rolled back. | A concurrent run gets a clear error, not a silent overwrite. | Intended (single-user MVP) |
| IDX-7 | **Embedding quota is spent before the write.** If the database write fails, the embeddings are discarded. | Wasted quota on a DB failure; never partial rows. | Intended (spec: embed before mutating) |
| IDX-8 | **Database error messages show only the exception class** (for example `CheckViolation`), not the driver text, which may contain row values or connection details; the driver exception is not chained. | Debugging a DB failure may need the PostgreSQL server log. | Intended |
| IDX-9 | **Exit codes:** 0 for indexed/replaced/skipped, 1 for errors and for cancel, 2 for invalid arguments, 130 for Ctrl+C. | A cancelled run is distinguishable from a skip in scripts. | Intended |
| IDX-10 | **Elapsed time includes time spent at the interactive prompt.** | The reported duration can overstate processing time in `ask` mode. | Limitation |
| IDX-11 | **Chunk `metadata` stores only `start_char`/`end_char`** (offsets into the cleaned extracted text). | Enough to locate a chunk in the extracted text; not in the original file. | Intended |
| IDX-12 | **Database integration tests use the development database.** They only write documents under the pytest temporary directory and delete them after each test. | A test process killed mid-test can leave rows whose source path is under the pytest temp directory. | Limitation |

## Search (`src/search_service.py`, `src/database.py`, `search.py`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| SRCH-1 | **No similarity threshold.** Every search returns the `top-k` nearest chunks, however unrelated they are. | An off-topic query still gets results. The CLI says that results are the nearest chunks, not a guarantee of relevance. | Intended (spec) |
| SRCH-2 | **Similarity scores are not calibrated relevance.** With `gemini-embedding-001` the scores fall in a narrow band; in the known-answer evaluation, correct top hits scored 0.64-0.75. | Compare scores within one query only. A fixed cut-off would not carry over between queries. | Intended |
| SRCH-3 | **Exact nearest-neighbor search (sequential scan); there is no HNSW index.** | Search time grows linearly with the number of chunks. Fine at the target scale; add an HNSW index (`vector_cosine_ops`) only after a measured need. | Intended (spec) |
| SRCH-4 | **`--filename` is a case-insensitive exact match on the stored filename only:** no path, no wildcards, no partial names. Filenames are not unique. | `guide.pdf` matches every indexed `guide.pdf` in any folder; `guide` matches nothing. | Intended |
| SRCH-5 | **Only chunks of documents embedded with the current model (`gemini-embedding-001`) are searched and counted.** | A query vector is never compared with vectors from another model. Every document indexed by this application uses that model, so nothing is excluded in practice. | Intended |
| SRCH-6 | **An empty index (or no chunks for the `--filename`) is detected before Gemini is called.** | The query is not sent to Google when there is nothing to search; the CLI prints a helpful message and exits 0. | Intended |
| SRCH-7 | **Results from the `overlap` strategy can repeat text.** Neighbouring chunks share up to `--overlap` characters, so the top results can be overlapping slices of the same passage. | Less variety in the top-k results. No de-duplication or reranking (out of scope). | Limitation |
| SRCH-8 | **Search results print the full chunk text.** | Required by the spec. Indexing progress output still never shows document text. | Intended (spec) |
| SRCH-9 | **The known-answer evaluation is small** (`tests/test_search_live.py`: 4 documents, 12 chunks, 9 paraphrased queries, all ranked first when last run) **and is opt-in**, because it calls the real Gemini API. | A smoke test of retrieval quality, not a benchmark. | Limitation |
| SRCH-10 | **Search integration tests shadow the real tables with temporary copies** (`isolated_db_conn`), because search covers all chunks and the development database holds real documents. PostgreSQL resolves unqualified table names in `pg_temp` first. | Tests never read or change existing documents, and the empty-database case can be tested. | Intended |
| SRCH-11 | **In terminals without UTF-8 output (legacy Windows console), result panels use ASCII borders** (`+---+`). | Cosmetic only. | Limitation |
| SRCH-12 | **One integration test run (`pytest -m integration`) took 8m44s instead of about 5 s while developing M4,** and then passed. It did not happen again in five more runs, and no database lock wait was visible afterwards. The cause is unknown; an outside database session or a Docker networking stall are possibilities. The `isolated_db_conn` fixture now sets `lock_timeout = '10s'`, so a lock conflict there fails fast instead of hanging. | A slow run is possible but was not reproduced. | Limitation (unexplained) |

## Project and environment

| ID | Issue | Impact | Status |
|---|---|---|---|
| ENV-1 | **Tested only on Python 3.14.2 (Windows).** The spec targets Python 3.11+. | Older Python versions are unverified. | Limitation |
| ENV-2 | **The inherited `.gitignore` template ignores any `lib/` and `data/` directory.** | A future source directory with either name would be silently untracked. | Limitation |
| ENV-3 | **Changes to `db/init.sql` do not migrate an existing database volume.** The script runs only on first initialization; it is idempotent and can be re-applied manually. | Schema changes need a deliberate migration. `docker compose down -v` deletes all data. | Intended (spec) |
| ENV-4 | **Regenerated DOCX fixtures are not byte-identical**, because python-docx stores timestamps. | `git status` shows them as modified after running the generator. | Intended |
| ENV-5 | **Database integration tests skip (not fail) when PostgreSQL is unavailable.** | A run without the database can look green; check the skip count. | Intended |
| ENV-6 | **`google-genai` is pinned to `>=3.6,<4`.** Only 3.6.1 was verified. The SDK transport tests inject an `httpx2` client (or `httpx`, used by older SDKs) with an in-memory transport. | A future SDK that changes its HTTP layer may need test updates. | Limitation |

---

## Resolved

| ID | Issue | Fix |
|---|---|---|
| RES-1 | **Headings were left dangling at chunk ends.** Greedy packing glued the next section's heading (`VPN Troubleshooting`, page 2 of `sample.pdf`) onto the end of the previous chunk, so the section's chunk lost its title. | A heading-like last unit now moves forward to start the next chunk when it fits there with the following unit (commit `6140e3d`). |
| RES-2 | **Oversized paragraphs were cut at arbitrary words.** Paragraph chunks ended mid-sentence (`...follow`, `...of the`) and preceding headings became tiny standalone chunks. | Oversized paragraphs now split at sentence boundaries first; only an oversized sentence is split at word boundaries (commit `6140e3d`). |
| RES-3 | **Chunk-boundary tests were missing.** Tests checked size, order, coverage, and word boundaries, but not that sentence/paragraph chunks start and end on unit boundaries, so RES-1 and RES-2 passed. | Added boundary-alignment, heading, fixture-level, and strategy-difference tests; each was verified to fail with its fix disabled (commit `6140e3d`). |
| RES-4 | **Requested overlap was lost on hard splits.** When a token longer than `chunk_size` was split, the next window skipped to the previous chunk's end, so there was no overlap. | The next window now keeps the requested overlap mid-token in that case (found during Milestone 1 development, before its first commit). |
| RES-5 | **A config test leaked a fake `GEMINI_API_KEY` into later tests.** `test_load_env_file_loads_values` removed the variable with `monkeypatch.delenv(..., raising=False)`, which records nothing when it is unset, then `load_env_file` set `from-file` outside monkeypatch. When the live Gemini tests ran in the same pytest process, they failed with `API_KEY_INVALID`. | The test now calls `monkeypatch.setenv` before `delenv`, so the original state is restored (found and fixed in Milestone 3). |
| RES-6 | **Search results cropped long chunk lines.** `search.py` creates its console with `soft_wrap=True` (so messages never break paths or IDs), and Rich then crops panel lines wider than the terminal instead of wrapping them. A 165-character chunk line lost its ending (`... reinstall the c`) in a manual run. Unit tests used only short chunk texts, so they passed. | The result panel is printed with `soft_wrap=False`, so chunk text wraps inside the panel. A regression test renders a 280-character line at 60 columns and checks that every word is shown (found in manual Milestone 4 testing). |
