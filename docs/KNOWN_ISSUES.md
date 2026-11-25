# Known Issues and Limitations

This file tracks known issues in the current implementation: deliberate
design decisions, accepted limitations, and items deferred to a later
milestone. It is updated as milestones are completed.

**Last updated:** Milestone 6 (hardening, documentation, and release readiness).

## Status key

| Status | Meaning |
|---|---|
| **Intended** | Deliberate behavior required or allowed by `PROJECT_SPEC.md`, or a conscious trade-off. Not planned to change in the MVP. |
| **Limitation** | Not intended. Accepted for the MVP because a fix would add complexity or a dependency. Candidate for future improvement. |
| **Deferred** | Not done yet; scheduled for the milestone shown. |
| **Resolved** | Was a defect; fixed. Kept here for history. |

## High-priority issues

Found while indexing a real 79-page PDF on Gemini's free tier (details in
[Milestone 4 manual test findings](#milestone-4-manual-test-findings-real-document)).
They decide whether indexing real documents works at all on a free API key.

| ID | Issue | State |
|---|---|---|
| TEST-7 | The free tier allows 100 embedded texts per minute and **1,000 per day**; every chunk and every query counts. One indexing of a 79-page PDF uses 235–403 of the daily 1,000. | **Open.** Quota limit, documented. |
| TEST-8 | **A failed indexing run still uses up daily quota:** batches embedded before the failure count, but their vectors are discarded (all-or-nothing). | **Open.** No fix yet. |
| TEST-9 | The 429 message always said "Wait a minute", even when the daily quota was used up and the API asked to wait about 19.5 hours. | **Resolved.** The message names the quota and the wait. |
| TEST-10 | Files of about 400 chunks failed on the per-minute limit, because the SDK's blind backoff (about 60 s in total) ignored the API's suggested delay. | **Resolved.** The suggested delay is honoured, up to 5 waits per request. A full 403-chunk run succeeded live in Milestone 6. |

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
| EMB-4 | **Transient errors are retried by the SDK's `HttpRetryOptions`:** 5 attempts with about 4, 8, 16, 32 seconds of backoff plus jitter, for HTTP 408/5xx and connection errors/timeouts. **Rate limits (429) are handled by `GeminiEmbedder`** (since the M4 follow-up): a daily-quota error fails at once with `EmbeddingQuotaExceededError`; a per-minute error waits the API's `retryDelay` plus 1 s and resends the same batch, at most 5 times; a suggested wait above 120 s is not waited out. Each wait is announced through the `notify` callback. | Per-minute limits are waited out efficiently, and a used-up daily quota is reported clearly. Near the daily cap, Gemini reports the per-minute violation first, so the daily error can take about a minute to appear (TEST-11). | Intended |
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
| IDX-12 | **Database integration tests use the development database.** They only write documents under the pytest temporary directory and delete them after each test (the folder-indexing and deletion tests too). | A test process killed mid-test can leave rows whose source path is under the pytest temp directory. | Limitation |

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
| SRCH-9 | **The known-answer evaluation is small** (`tests/test_search_live.py`: 4 documents, 12 chunks, 9 paraphrased queries; all 9 ranked first in the Milestone 6 run, with scores 0.6408–0.7508) **and is opt-in**, because it calls the real Gemini API. | A smoke test of retrieval quality, not a benchmark. | Limitation |
| SRCH-10 | **Search integration tests shadow the real tables with temporary copies** (`isolated_db_conn`), because search covers all chunks and the development database holds real documents. PostgreSQL resolves unqualified table names in `pg_temp` first. | Tests never read or change existing documents, and the empty-database case can be tested. | Intended |
| SRCH-11 | **In terminals without UTF-8 output (legacy Windows console), result panels use ASCII borders** (`+---+`). | Cosmetic only. | Limitation |
| SRCH-12 | **One integration test run (`pytest -m integration`) took 8m44s instead of about 5 s while developing M4,** and then passed. It did not happen again in five more runs, and no database lock wait was visible afterwards. The cause is unknown; an outside database session or a Docker networking stall are possibilities. The `isolated_db_conn` fixture now sets `lock_timeout = '10s'`, so a lock conflict there fails fast instead of hanging. | A slow run is possible but was not reproduced. | Limitation (unexplained) |

## Folder indexing (`src/folder_indexing.py`, `index_documents.py --folder`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| FLD-1 | **A duplicate decision of `cancel` stops the whole batch.** The spec defines `cancel` for one file ("exits without changes") but not for a batch. In folder mode it stops processing: files already done stay stored, the rest are reported as *not processed*, exit 1. `skip` skips just the one file. | `--on-duplicate cancel` acts as "stop at the first duplicate"; answering `cancel` at the prompt (or end-of-input) aborts the batch cleanly. | Intended (interpretation of spec section 4) |
| FLD-2 | **A Gemini quota error fails only the current file; the batch continues** (AGENTS: one failed file must not stop the others). After a per-minute failure the next file usually succeeds, because the minute has passed. With a used-up daily quota, every remaining file is still extracted locally and fails on its first embedding request; near the daily cap Gemini reports per-minute errors first (TEST-11), so each file can wait up to about a minute before failing. | A large batch run after the daily quota is gone takes longer to finish failing; no data is lost or partially written. Possible future fix: stop the batch on a daily-quota error and report the remaining files as not processed. | Limitation |
| FLD-3 | **Every file with a `.pdf`/`.docx` extension is attempted**, including Office lock files (`~$report.docx`, created while Word has the file open) and other non-documents. | They fail individually as corrupt/unreadable files and are counted as failed (exit 1). | Limitation |
| FLD-4 | **Symbolic links to folders are not followed with `--recursive`**, and a subfolder that cannot be listed is skipped with a warning. Symbolic links to files are indexed (under the resolved target path). | Prevents link cycles; linked folders must be indexed separately. | Intended |
| FLD-5 | **One strategy and one set of chunk settings for the whole batch.** | Per-file settings need separate runs (or `--file`). | Intended (spec) |
| FLD-6 | **Files in the same batch can be duplicates of each other.** The second one meets the record stored for the first and the duplicate policy applies (`ask` without a terminal fails it). | Expected behavior; the summary shows it as skipped/failed with the existing document ID. | Intended |
| FLD-7 | **The folder scan is a snapshot.** Files added during the run are not indexed; a file removed after the scan fails with `File not found`. | Re-run to pick up new files (existing ones are then duplicates; use `--on-duplicate skip`). | Intended |
| FLD-8 | **Per-file and total elapsed times include time spent at prompts** (duplicate and interactive prompts), as for single files (IDX-10). | Durations can overstate processing time in interactive runs. | Limitation |
| FLD-9 | **Progress output is 3-4 lines per file** (stage lines plus the outcome), and still nothing is shown while one file's chunks are being embedded (TEST-6). | Long output for folders with hundreds of files; the summary table at the end collects the outcomes. | Limitation |
| FLD-10 | **The interactive prompts (`--interactive`, the per-file duplicate prompt, and the delete confirmation) were verified with scripted Rich prompts in unit tests, not in a real console session.** The non-interactive paths were run for real against the development database. | A terminal-specific rendering problem would not be caught by the tests. | Limitation (manual console check recommended) |
| FLD-11 | **The batch summary table repeats each failure message in full.** In an 80-column terminal the Details column is about 22 characters wide, so the daily-quota message wraps to about 19 lines per file (seen in Milestone 6 with 4 files). The same message was already printed under each file. | A batch that fails on quota produces a very long summary. Possible fix: show only the first sentence in the table. | Limitation |

## Document management (`src/document_manager.py`, `manage_documents.py`)

| ID | Issue | Impact | Status |
|---|---|---|---|
| MGT-1 | **Deletion needs an interactive confirmation or `--yes`.** The prompt defaults to *no*; without a terminal and without `--yes` nothing is deleted (exit 1), so automation never hangs. | Scripts must pass `--yes` explicitly. | Intended (spec) |
| MGT-2 | **A declined or unconfirmable deletion exits 1,** like a cancelled indexing run (IDX-9). | Scripts can tell "deleted" from "not deleted". | Intended |
| MGT-3 | **`--list` prints every document with no paging or filtering.** | Fine at the target scale (dozens to hundreds); very long lists need a pager. | Limitation |
| MGT-4 | **The list stacks filename, path, and ID in one column** (and settings and timestamps one per line), so a row is 3+ lines tall. | Fits an 80-column terminal without cropping and never splits the ID; uses more vertical space than one line per document. | Intended |
| MGT-5 | **Deleting a document does not touch the source file**, and the chunk count shown in the confirmation can change if the document is re-indexed before you answer; the final message reports the count actually deleted (the row is locked during the delete). | No surprise file deletions. | Intended |
| MGT-6 | **Only one document can be deleted per command;** chunk-level deletion and delete-all are not supported. | Bulk clean-up needs one command per ID. | Intended (spec) |

## Milestone 4 manual test findings (real document)

Manual search test on a real public document: the *Python Reference Manual,
Release 2.1.1* (`tests/tal/pymanual.pdf`, 79 pages with text, 192,545 extracted
characters; committed with the local chunk-preview script `tests/tal/preview_chunks.py`). The document was indexed with several setups,
and the same three queries were run after each indexing.

| Setup | Chunks | Indexing time |
|---|---|---|
| `paragraph`, chunk size 1000 | 235 | 135.35 s |
| `sentence`, chunk size 600 | 390 | 216.69 s |
| `overlap`, chunk size 1000, overlap 200 | 241 | 134.61 s |
| `paragraph`, chunk size 600 | 403 | Failed four times on the free-tier quota (TEST-7, TEST-10); indexed successfully on the Milestone 6 retest with a raised quota (time not recorded) |

| Query | `paragraph` / 1000: top result | `sentence` / 600: top results | Verdict |
|---|---|---|---|
| A. "how to read from file?" | §8.2 "File input", PDF page 61 (0.6410) | §8.2 (0.6554), then "code blocks" (0.6502) | Wrong section in both. The manual has no real answer (see TEST-1). |
| B. "how to handle exceptions?" | §4.2 Exceptions, PDF page 32 (0.7087) | §4.2, two relevant chunks (0.6970, 0.6950) | Correct in both |
| C. "bit wise" | §5.7/5.8 shift and bitwise grammar, PDF page 42 (0.6841) | Definitions of `&`, `^`, `\|` (reported as 0.979; probably 0.6979, not confirmed) | Correct in both; `sentence` / 600 is more precise |

`overlap` / 1000 / 200, top 3 results (`--top-k 3`):

| Query | #1 | #2 | #3 | Verdict |
|---|---|---|---|---|
| A | 0.6309, page 61, §8.1–8.3 (mentions the "readline() method of file objects") | 0.6279, page 61, the neighbouring overlapping chunk | 0.6232, page 54, `exec`: "If it is an open file, the file is parsed until EOF" | No real answer (TEST-1); the closest mentions of file objects in the manual |
| B | 0.7046, page 32, §4.2 Exceptions | 0.6906, page 57, §7.4 how `except` clauses are matched | 0.6884, page 57, §7.4 "The try statement" with its grammar | All relevant; adds the actual `try`/`except` syntax |
| C | 0.6930, page 42, §5.8 bitwise grammar and `&` | 0.6704, page 42, `^` and `\|` definitions | 0.6572, page 41, unary `~` bit-wise inversion | All relevant; also finds `~` from another section |

Result: the correct section ranked first for 2 of 3 queries in every setup
that was indexed. The query without an answer in the document got the lowest
scores (A: 0.62–0.66, against 0.66–0.71 for B and C), which is consistent
with SRCH-2. For this reference manual of short definitions, `sentence` / 600
and `overlap` / 1000 both beat `paragraph` / 1000. `overlap` gave the best
top-3 coverage at 40% less cost than `sentence` / 600, but neighbouring
overlapping chunks took two of the three slots for A and C (SRCH-7), and its
chunks start mid-sentence (CHK-2). The four failed `paragraph` / 600 attempts
each left the stored `overlap` version intact, confirming in a live run that
a failed embedding changes nothing in the database. Issues TEST-1 to TEST-6
were found by re-extracting the PDF locally (no Gemini calls); TEST-7 to
TEST-11 come from the quota errors.

| ID | Issue | Impact | Status |
|---|---|---|---|
| TEST-1 | **Query A has no answer in the test document.** The Reference Manual describes the language; reading files belongs to the Library Reference. The only relevant text is one sentence on PDF page 22 ("File objects are created by the open() built-in function…") plus index entries. Search returned the nearest match, the grammar for reading *programs* from files. | A miss caused by the document's content, not by search. No similarity threshold exists (SRCH-1), so nearest results are always shown. | Intended (spec) |
| TEST-2 | **Typographic ligatures are kept in extracted text.** The PDF stores "fi" and "fl" as single characters `ﬁ` (U+FB01) and `ﬂ` (U+FB02), 474 times in total. "file" appears 42 times as `ﬁle` and once as plain `file`. NFC normalization (spec section 6) does not expand ligatures. | The query word "file" may not match the stored `ﬁle`, which likely weakened query A. **Proposed fix:** expand only the ligature characters U+FB00–U+FB06 in `text_normalization.py`. That changes the content hash of affected PDFs: re-indexed files still match by path, but a copy at another path would no longer be found as a duplicate. | Limitation (fix proposed, not implemented) |
| TEST-3 | **pypdf's layout mode garbles parts of this PDF.** It produced 61 inline keywords glued to the word before them (`theraise`, `thetry`, `isSystemExit`), interleaved lines from neighbouring paragraphs on page 61, and page headers merged into sentences (`…interactive4.2. Exceptions 27`, 5 occurrences). Plain mode has none of these problems (0 glued keywords) but finds only 79 paragraph breaks instead of 488, one per page, which would break the `paragraph` strategy. | Noisier chunk text and embeddings for PDFs like this one; the jumbled text appears in results for query A. Extends EXT-1 and EXT-2. Fixing it means a different PDF extraction approach (for example plain mode with separate paragraph detection). | Limitation (not addressed in the MVP; Milestone 6 added no features) |
| TEST-4 | **Page numbers are PDF page positions, not printed page numbers.** Result B is shown as page 32, but the manual's own number on that page is 27 (5 front-matter pages). | Users who check the printed page number look in the wrong place. pypdf can read the printed labels (`PdfReader.page_labels`), which could be stored in chunk `metadata` and shown. | Limitation (fix proposed, not implemented) |
| TEST-5 | **Indexing time is dominated by Gemini's rate limit.** Extraction took 1.0 s and chunking was instant, but every successful run took about 0.56–0.57 s per chunk (135 s / 235, 217 s / 390, 135 s / 241). That matches the free tier's limit of 100 embedded texts per minute, which the API's quota details later confirmed (TEST-7). | Roughly one minute per 100 chunks, and smaller chunks take proportionally longer. Not a defect. | Limitation |
| TEST-6 | **No progress is shown during embedding.** The output stays on `Generating embeddings for N chunks…` for the whole wait (more than 3 minutes for 390 chunks). | Long runs look frozen. **Proposed fix:** report progress after each batch of 100. Rate-limit waits are announced since the TEST-10 fix, but normal batches are still silent. | Limitation (partly addressed) |
| TEST-7 | **The free tier has two embedding quotas: 100 texts per minute and 1,000 per day** (quota IDs `EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier` and `…PerDay…`, read from the API's 429 details). Every chunk and every search query counts as one request. | One indexing of this 79-page manual uses 235–403 of the daily 1,000, so it can be re-indexed only about 3 times a day; comparing chunking setups exhausts the quota quickly. The daily quota resets about 24 hours later (the API reported its reset as a `retryDelay` of 70,232 s). | **High priority.** Limitation (quota) |
| TEST-8 | **A failed indexing run still uses up daily quota.** Batches embedded before a failure count against the quota, but `embed_documents` is all-or-nothing (EMB-5), so their vectors are discarded. Four failed `paragraph` / 600 attempts on 25 Nov 2026 used up the rest of that day's quota. | On the free tier a failure is expensive: retrying the same file spends the quota again. Possible future fix: cache embeddings by chunk-text hash, so a retry re-uses vectors that were already generated. | **High priority.** Limitation (open) |
| TEST-9 | **The 429 message was misleading.** It always said "rate limit or quota exceeded, and retries with backoff did not succeed. Wait a minute and try again", even for the daily quota, where the API asked to wait 70,232 s. | Users retried every minute for no reason. | **High priority. Resolved (M4 follow-up):** the message names the quota and its limit and gives the API's wait (for example `the daily quota (1,000 requests per day) is used up … the API asks to wait about 19 h 17 min (around 09:59 local time)`). Verified live. |
| TEST-10 | **Files of about 400 chunks failed on the per-minute limit.** The SDK retried 429 with blind backoff (about 60 s in total) and never read the API's `retryDelay`. With batches of 100 and a limit of 100 per minute, each batch needs about a minute of waiting, which is right at that budget: a 390-chunk run got through, three 403-chunk runs did not. | Large files could not be indexed reliably on the free tier. | **High priority. Fix implemented (M4 follow-up):** `GeminiEmbedder` handles 429 itself and waits exactly the suggested delay, up to 5 times per request (EMB-4). Verified live that the waits follow the API's delays (4 s, then 60 s). **Milestone 6:** the 403-chunk `paragraph` / 600 run was repeated with a raised quota and replaced the stored document (same ID, 403 chunks, 73 pages). Whether per-minute waits occurred in that run was not recorded, because the higher quota may not have triggered them. |
| TEST-11 | **Near the daily cap, Gemini reports the per-minute violation first.** In a live check with the daily quota almost used up, a 100-text batch received two per-minute 429s (waited 4 s and 60 s) before the daily 429. | A used-up daily quota takes about a minute to be reported instead of failing at once. The message is still correct. | Limitation |

## Project and environment

| ID | Issue | Impact | Status |
|---|---|---|---|
| ENV-1 | **Tested only on Python 3.14.2 (Windows).** The spec targets Python 3.11+. | Older Python versions are unverified. | Limitation |
| ENV-2 | **The inherited `.gitignore` template ignores any `lib/` and `data/` directory.** | A future source directory with either name would be silently untracked. | Limitation |
| ENV-3 | **Changes to `db/init.sql` do not migrate an existing database volume.** The script runs only on first initialization; it is idempotent and can be re-applied manually. | Schema changes need a deliberate migration. `docker compose down -v` deletes all data. | Intended (spec) |
| ENV-4 | **Regenerated DOCX fixtures are not byte-identical**, because python-docx stores timestamps. | `git status` shows them as modified after running the generator. | Intended |
| ENV-5 | **Database integration tests skip (not fail) when PostgreSQL is unavailable.** | A run without the database can look green; check the skip count. | Intended |
| ENV-6 | **`google-genai` is pinned to `>=3.6,<4`.** Only 3.6.1 was verified. The SDK transport tests inject an `httpx2` client (or `httpx`, used by older SDKs) with an in-memory transport. | A future SDK that changes its HTTP layer may need test updates. | Limitation |
| ENV-7 | **The database port was published on all network interfaces.** `docker-compose.yml` (as given in spec section 12) mapped `"${POSTGRES_PORT:-5432}:5432"`, so Docker listened on `0.0.0.0` and `[::]` (verified with `docker port`), not only on localhost. | Other machines on the same network could reach PostgreSQL if the host firewall allowed it; only the password protected the data. | **Resolved (M6):** the port is mapped as `"127.0.0.1:${POSTGRES_PORT:-5432}:5432"` (spec section 12 updated); `docker port` now shows `127.0.0.1:5432` only. `POSTGRES_URL` must use `127.0.0.1`: with `localhost`, Windows tries IPv6 `::1` first, and the refused connection added 5.0 s to every connection (0.01 s with `127.0.0.1`, measured). An existing `.env` that still uses `localhost` must be updated. |
| ENV-8 | **No continuous integration.** Tests run only locally; nothing runs them on push or pull request. | A regression can be merged unnoticed. Unit tests need no database or API key, so a CI job for them would be simple. | Limitation |
| ENV-9 | **Dependencies use version ranges without a lock file.** `requirements.txt` gives lower and upper bounds only. | A fresh install can resolve to newer, unverified versions; installs are not byte-for-byte reproducible. | Limitation |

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
