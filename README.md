# Document Indexing & Retrieval Pipeline

A local, single-user Python CLI that turns a folder of PDF and DOCX files into a
**searchable semantic knowledge base**. It extracts and chunks the text,
embeds every chunk with Google's `gemini-embedding-001`, stores text and vectors
in PostgreSQL + pgvector, and answers natural-language queries with the
most similar chunks.

```text
"Where can I charge my electric car?"  →  office_facilities.docx · "Parking" section
```

**What it does**

- Indexes a single file or a whole folder (optionally recursive, optionally picking files interactively).
- Three chunking strategies: `overlap`, `sentence`, and `paragraph`, with configurable size and overlap.
- Detects duplicates (same path, identical bytes, or identical extracted text) and asks before replacing anything.
- Ranks chunks by cosine similarity across all documents, with an optional filename filter.
- Lists and deletes indexed documents.
- Never leaves a half-indexed document: all embeddings are generated first, then the document and its chunks are written in one transaction.

> [!IMPORTANT]
> **Not a fully local pipeline.** Extraction, chunking and storage run on your
> machine, but **each chunk's text and each search query are sent to Google's
> Gemini API** to compute embeddings. Original files are never uploaded. Use
> synthetic or public documents.

Out of scope: OCR, LLM answer generation (RAG), web UI. See [Limitations](#limitations).

---

## Architecture

```mermaid
flowchart LR
    subgraph CLI["CLI scripts · argparse + Rich"]
        IDX["index_documents.py"]
        SRCH["search.py"]
        MGT["manage_documents.py"]
    end

    subgraph SVC["Services · src/"]
        FOLD["folder_indexing"]
        INDEX["indexing_service"]
        SEARCH["search_service"]
        MANAGE["document_manager"]
    end

    subgraph CORE["Pipeline modules · src/"]
        EXT["extractors<br/>pypdf · python-docx"]
        NORM["text_normalization"]
        CHUNK["chunking<br/>overlap · sentence · paragraph"]
        DUP["duplicate_detector<br/>SHA-256 hashes"]
        EMB["embeddings<br/>GeminiEmbedder"]
        DB["database<br/>psycopg 3 + pgvector"]
    end

    GEMINI[("Gemini API<br/>gemini-embedding-001<br/>768 dimensions")]
    PG[("PostgreSQL 16 + pgvector<br/>Docker Compose")]

    IDX --> FOLD --> INDEX
    IDX --> INDEX
    SRCH --> SEARCH
    MGT --> MANAGE

    INDEX --> EXT --> NORM
    INDEX --> CHUNK
    INDEX --> DUP
    INDEX -. injected .-> EMB
    INDEX -. injected .-> DB
    SEARCH -. injected .-> EMB
    SEARCH -. injected .-> DB
    MANAGE -. injected .-> DB

    EMB <-->|"chunk / query text → vectors"| GEMINI
    DB <--> PG
```

The CLI scripts only parse arguments and render output. The services hold the
logic and receive the embedder and the database store by injection, so the unit
tests run with fakes and no network. Errors are raised as typed exceptions
(`src/exceptions.py`) and printed as one-line messages without tracebacks or
secrets.

**Storage:** two tables (schema in [`db/init.sql`](db/init.sql)).
`documents` holds one row per source file: path, hashes, strategy and chunk
settings, and the embedding model. `document_chunks` holds each chunk's text,
`VECTOR(768)` embedding, chunk index and page number. Deleting a document
cascades to its chunks. Search is an exact cosine-distance scan (`<=>`), which
is enough for hundreds of documents.

<details>
<summary><b>Indexing flow</b>: what happens to one file (click to expand)</summary>

```mermaid
flowchart TD
    A["CLI receives file"] --> B{"PDF or DOCX?"}
    B -->|No| B1["Unsupported type"]
    B -->|Yes| C{"File exists?"}
    C -->|No| C1["Report missing file"]
    C -->|Yes| D["Extract text and metadata<br/>(PDF page numbers, DOCX tables)"]
    D --> E{"Extractable text?"}
    E -->|No| E1["Report no text<br/>(OCR is not supported)"]
    E -->|Yes| F["Normalize text, calculate hashes,<br/>create chunks"]
    F --> G{"Duplicate detected?<br/>same path · file hash · text hash"}
    G -->|Yes| H["Ask user for decision<br/>or apply --on-duplicate"]
    H -->|Skip or Cancel| H1["Exit without changes"]
    H -->|Replace| V
    G -->|No| V["Validate chunks<br/>(≤ 2,048 tokens, never truncated)"]
    V --> I["Generate Gemini embeddings<br/>RETRIEVAL_DOCUMENT"]
    I --> J{"All embeddings successful?<br/>768 finite values each"}
    J -->|No| J1["Abort: no partial insertion"]
    J -->|Yes| K["Database transaction:<br/>insert or replace document and all chunks"]
    K --> L["Commit"] --> M["Show indexing summary"]
```

Everything before the embedding step is local and read-only, so `skip`,
`cancel`, and every extraction error cost no API quota. A failed replace leaves
the previous version of the document intact. In folder mode each file runs
through this flow in its own transaction, so one failure doesn't stop the batch.

</details>

<details>
<summary><b>Search flow</b>: how a query becomes ranked results (click to expand)</summary>

```mermaid
flowchart TD
    A["CLI receives query"] --> B{"Valid query?<br/>non-empty text"}
    B -->|No| B1["Report validation error"]
    B -->|Yes| C{"Valid top-k?<br/>1 to 100, default 5"}
    C -->|No| B1
    C -->|Yes| D{"Any indexed chunks?<br/>(matching --filename)"}
    D -->|No| D1["Helpful message;<br/>query is not sent to Gemini"]
    D -->|Yes| E["Gemini query embedding<br/>RETRIEVAL_QUERY · same model and dimensions"]
    E --> F["PostgreSQL vector similarity search"]
    F --> G["Filter optional document criteria<br/>(--filename)"]
    G --> H["Order by cosine distance"]
    H --> I["Return top-k chunks"]
    I --> J["Display filename, page, text and score"]
```

Steps F–I are one parameterized SQL query: an optional case-insensitive
filename condition, then `ORDER BY embedding <=> query_vector, id LIMIT top_k`.
The score shown is `1 − (embedding <=> query_vector)`.

</details>

---

## Quick start

**Prerequisites:** Python 3.11+ (verified on 3.14), Docker with Docker
Compose, and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure: set GEMINI_API_KEY and a real POSTGRES_PASSWORD
cp .env.example .env               # Windows: copy .env.example .env

# 3. Start the database (PostgreSQL 16 + pgvector; schema is created on first start)
docker compose up -d
python -m src.database             # health check: should end with "Database health: OK"
```

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemini Developer API key used for all embeddings. |
| `POSTGRES_URL` | Connection URL used by the app, e.g. `postgresql://document_app:PASSWORD@127.0.0.1:5432/document_retrieval`. Its user, password, database and port must match the values below. Use `127.0.0.1`, not `localhost`: the database listens on IPv4 localhost only. |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `POSTGRES_PORT` | Used by Docker Compose to create the database. |

`.env` is git-ignored. Secrets are never printed: error messages name the
missing variable, not its value.

Stopping the database: `docker compose down` keeps your data in the
`postgres_data` volume. `docker compose down -v` **deletes all indexed data**.

---

## Usage

### Index

```bash
python index_documents.py --file report.pdf --strategy paragraph
python index_documents.py --file notes.docx --strategy sentence --chunk-size 600
python index_documents.py --file report.pdf --strategy overlap --chunk-size 1000 --overlap 200

python index_documents.py --folder ./docs --strategy paragraph             # top-level PDF/DOCX files
python index_documents.py --folder ./docs --recursive --strategy sentence  # include subfolders
python index_documents.py --folder ./docs --interactive                    # pick files, strategy and sizes at prompts
```

| Strategy | How text is split | Best for |
|---|---|---|
| `paragraph` | Packs whole paragraphs up to `--chunk-size`; oversized paragraphs split at sentences | Structured documents with clear sections |
| `sentence` | Packs whole sentences up to `--chunk-size` (abbreviation- and decimal-aware) | Dense text of short definitions or rules |
| `overlap` | Fixed windows of `--chunk-size` characters that share `--overlap` characters, cut at word boundaries | Unstructured text; context that spans boundaries |

Sizes are in **characters** (default 1000; overlap default 200, only for
`overlap`, and smaller than the chunk size). Invalid combinations are rejected
rather than silently adjusted. Each source file has **one active
representation**: re-indexing it with other settings replaces the old chunks.

Table-of-contents entries (`2. Methodology ........ 8`) are dropped during
extraction for both PDF and DOCX, so ToC pages don't outrank the sections they
list. Documents indexed before this filter keep their old chunks until you
re-index them with `--on-duplicate replace`. They are still recognized as
duplicates by path and file hash, although their extracted-text hash changes.

Two more clean-ups keep noise out of the index (and off your Gemini quota):

- A phrase that a PDF drew several times on top of itself
  (`...previous surveyprevious surveyprevious survey`) is collapsed to one copy.
- A PDF page whose whole text is under 50 characters (`7`, `Page 1 of 2`) is not
  indexed as its own chunk.

When a paragraph or sentence longer than `--chunk-size` is split at word
boundaries, the last two pieces are balanced so the tail is not a fragment.

<details>
<summary><b>Choosing a strategy</b>: trade-offs and measured results (click to expand)</summary>

The strategy decides where chunk boundaries fall. That trades coherent units
against precise matches and cost. Every chunk is one Gemini request, so the
chunk count is also the quota cost and the indexing time (about 0.57 s per
chunk on the free tier).

| | `paragraph` | `sentence` | `overlap` |
|---|---|---|---|
| **Strength** | Each chunk is a coherent idea, and headings stay with their text. Fewest chunks, so cheapest. | Small, focused chunks; a query lands on the exact rule or definition. | Doesn't depend on document structure. Context that crosses a boundary appears in both neighbouring chunks. |
| **Weakness** | Large paragraphs mix topics, which blurs the embedding. Relies on the PDF marking paragraphs with vertical gaps; if it doesn't, it behaves like `sentence`. | More chunks, so more cost. The splitter is rule-based and English-oriented. One idea can spread over several chunks. | Chunks start and end mid-sentence. Neighbouring results repeat text. Overlap adds chunks: 1000/200 costs about 25% more than 1000/0. |
| **Chunk sizes** | Uneven | Fairly even | Most even |

**Measured on a real document** (the 79-page *Python Reference Manual 2.1.1*, same three queries per setup):

| Setup | Chunks (= requests) | Indexing time | Result |
|---|---|---|---|
| `paragraph` / 1000 | 235 | 135 s | Right section first for 2 of 3 queries; least precise |
| `sentence` / 600 | 390 | 217 s | Right section first for 2 of 3; most precise hits |
| `overlap` / 1000 / 200 | 241 | 135 s | Right section first for 2 of 3; best top-3 coverage, but overlapping neighbours filled 2 of the 3 slots |

The third query had no real answer in the manual, so every setup missed it.
For this dense reference text, `sentence` / 600 and `overlap` / 1000 beat
`paragraph` / 1000. On the [demo corpus](#demo-four-documents-nine-questions),
where each section is one paragraph, `paragraph` / 200 ranked all 9 queries
correctly.

**Chunk size matters as much as strategy.** Smaller chunks give sharper
matches but split answers across chunks and cost more. Larger chunks carry
more context but mix topics. The hard ceiling is Gemini's 2,048-token limit
per chunk; longer chunks are rejected, never truncated.

| Your documents | Suggested setup |
|---|---|
| Structured: policies, guides, DOCX with headings | `paragraph`, 800–1500 |
| Dense reference: definitions, FAQs, specifications | `sentence`, 400–600 |
| Messy or unstructured: poorly extracted PDFs, transcripts | `overlap`, 1000 with overlap 150–200 |

Compare chunk counts locally before spending quota (no API calls, no database):

```bash
python tests/tal/preview_chunks.py your.pdf --sizes 400 600 1000
```

</details>

**Duplicates.** A file is a duplicate if its path, its bytes (SHA-256), or its
normalized extracted text (SHA-256) match a stored document. `--on-duplicate`
decides what happens:

| Value | Effect |
|---|---|
| `ask` (default) | Shows the matching documents and prompts `skip / replace / cancel`. Without a terminal it exits with instructions and never hangs. |
| `skip` | Leaves the database unchanged (exit 0). |
| `replace` | Re-embeds and replaces the stored document's chunks in one transaction; the document ID is kept. Use `--replace-id UUID` if several documents match. |
| `cancel` | Exits without changes (exit 1). |

Nothing is ever replaced on a similarity score alone. Near-duplicate detection
is out of scope.

### Search

```bash
python search.py --query "How do I reset a password?"
python search.py --query "VPN keeps disconnecting" --top-k 10
python search.py --query "meal allowance" --filename travel_expense_policy.docx
```

Each result shows the **cosine similarity** (`1 − cosine distance`, higher is
closer), filename, PDF page, document and chunk IDs, strategy, and the chunk
text. There is no relevance threshold: you always get the *k* nearest chunks,
so compare scores within one query rather than across queries.

### Manage

```bash
python manage_documents.py --list                 # ID, filename, path, strategy, chunk count, timestamps
python manage_documents.py --delete <UUID>        # shows the document, asks for confirmation
python manage_documents.py --delete <UUID> --yes  # no prompt, for scripts
```

Every option, exit code and error message is documented in
[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md).

---

## Demo: four documents, nine questions

The repository ships a small synthetic corpus in
[`tests/fixtures/search_corpus/`](tests/fixtures/search_corpus): an IT security
policy (PDF), a remote work guide, a travel expense policy, and an office
facilities guide (DOCX). With `paragraph` chunks of 200 characters, each
section becomes one chunk (12 in total). The whole demo uses about 20 Gemini
requests.

```bash
# 1. Index the folder
python index_documents.py --folder tests/fixtures/search_corpus --strategy paragraph --chunk-size 200

# 2. Ask questions in your own words
python search.py --query "Where can I charge my electric car?" --top-k 3
python search.py --query "I typed the wrong password too many times and now I can't get in" --top-k 3
python search.py --query "How much can I spend on food while travelling?" --filename travel_expense_policy.docx --top-k 2

# 3. Re-index one file: the duplicate is detected
python index_documents.py --file tests/fixtures/search_corpus/remote_work_guide.docx --strategy paragraph --chunk-size 200 --on-duplicate skip

# 4. Re-chunk it with another strategy (replaces its chunks, keeps its ID)
python index_documents.py --file tests/fixtures/search_corpus/remote_work_guide.docx --strategy sentence --chunk-size 300 --on-duplicate replace

# 5. List, then delete a document
python manage_documents.py --list
python manage_documents.py --delete <UUID from the list> --yes
```

The queries deliberately avoid the documents' own wording, so a hit requires
semantic matching rather than keyword overlap:

| Query | Expected top result |
|---|---|
| I typed the wrong password too many times and now I can't get in | `it_security_policy.pdf` · Account Lockout |
| How long does a new password have to be? | `it_security_policy.pdf` · Password Policy |
| My phone with the login code app was stolen | `it_security_policy.pdf` · Multi-factor Authentication |
| remote connection to the company network keeps disconnecting | `remote_work_guide.docx` · Connecting Securely |
| Will the company pay for a desk chair for my home? | `remote_work_guide.docx` · Home Office Equipment |
| How do I get my money back after a business trip? | `travel_expense_policy.docx` · Claiming Expenses |
| How much can I spend on food while travelling? | `travel_expense_policy.docx` · Meal Allowance |
| Can I bring a guest into the building? | `office_facilities.docx` · Building Access |
| Where can I charge my electric car? | `office_facilities.docx` · Parking |

The same nine checks run automatically in the opt-in live test
`tests/test_search_live.py`.

### Real output

Captured from the commands above on a fresh database (Windows, 80-column
terminal). It is unedited, except that the local project path is shown as `.`
and trailing padding spaces are trimmed.

```text
$ python search.py --query "I typed the wrong password too many times and now I can't get in" --top-k 3
3 results for "I typed the wrong password too many times and now I can't get in" (top-k 3; searched 12 chunks in 4 documents)

#1  similarity 0.7134  it_security_policy.pdf, page 1
    Document c8ed3db5-b0b0-4c02-8f83-b7ea8bdb79bd  |  chunk 1 (id 2)  |  strategy paragraph
┌─────────────────────────────────────────────────────────────────────────────┐
│ Account Lockout                                                             │
│                                                                             │
│ After five failed sign-in attempts the account is locked for 15 minutes.    │
│ The service desk can unlock it sooner after verifying your identity.        │
└─────────────────────────────────────────────────────────────────────────────┘

#2  similarity 0.6372  it_security_policy.pdf, page 1
    Document c8ed3db5-b0b0-4c02-8f83-b7ea8bdb79bd  |  chunk 0 (id 1)  |  strategy paragraph
┌─────────────────────────────────────────────────────────────────────────────┐
│ Password Policy                                                             │
│                                                                             │
│ Passwords must be at least 14 characters long and are changed every         │
│ 180 days. Reusing any of the last ten passwords is not allowed.             │
└─────────────────────────────────────────────────────────────────────────────┘

#3  similarity 0.5927  it_security_policy.pdf, page 1
    Document c8ed3db5-b0b0-4c02-8f83-b7ea8bdb79bd  |  chunk 2 (id 3)  |  strategy paragraph
┌─────────────────────────────────────────────────────────────────────────────┐
│ Multi-factor Authentication                                                 │
│                                                                             │
│ All remote sign-ins require a one-time code from the authenticator app.     │
│ Report a lost phone so the old device can be removed from your account.     │
└─────────────────────────────────────────────────────────────────────────────┘

Elapsed 0.42 s. Similarity is 1 - cosine distance (higher is closer); results are the nearest chunks, not a guarantee of relevance.
```

The query shares almost no words with the answer ("wrong password too many
times" vs. "five failed sign-in attempts … locked"), yet it ranks first with a
clear gap to the next result.

<details>
<summary>Step 1: indexing the folder</summary>

```text
$ python index_documents.py --folder tests/fixtures/search_corpus --strategy paragraph --chunk-size 200
Found 4 PDF/DOCX files in .\tests\fixtures\search_corpus (top level only).
Indexing 4 files with paragraph, size 200.

[1/4] it_security_policy.pdf
    Extracting text from it_security_policy.pdf...
    Generating embeddings for 3 chunks with gemini-embedding-001...
    Saving to database...
    indexed: 3 chunks, document c8ed3db5-b0b0-4c02-8f83-b7ea8bdb79bd (0.65 s)
[2/4] office_facilities.docx
    Extracting text from office_facilities.docx...
    Generating embeddings for 3 chunks with gemini-embedding-001...
    Saving to database...
    indexed: 3 chunks, document 13bf0ed1-cd29-4814-9450-2c72fa706218 (0.40 s)
[3/4] remote_work_guide.docx
    Extracting text from remote_work_guide.docx...
    Generating embeddings for 3 chunks with gemini-embedding-001...
    Saving to database...
    indexed: 3 chunks, document 360325b4-9ed8-4605-a3bb-ec5f2d4be421 (0.40 s)
[4/4] travel_expense_policy.docx
    Extracting text from travel_expense_policy.docx...
    Generating embeddings for 3 chunks with gemini-embedding-001...
    Saving to database...
    indexed: 3 chunks, document d7d516b4-17d1-4a2e-86c1-cb8007b53c3c (0.38 s)

Batch summary
┌───┬─────────────────────┬───────────┬────────┬────────┬─────────────────────┐
│ # │ File                │ Status    │ Chunks │   Time │ Details             │
├───┼─────────────────────┼───────────┼────────┼────────┼─────────────────────┤
│ 1 │ it_security_policy. │ succeeded │      3 │ 0.65 s │ new document        │
│   │ pdf                 │           │        │        │ c8ed3db5-b0b0-4c02- │
│   │                     │           │        │        │ 8f83-b7ea8bdb79bd   │
│ 2 │ office_facilities.d │ succeeded │      3 │ 0.40 s │ new document        │
│   │ ocx                 │           │        │        │ 13bf0ed1-cd29-4814- │
│   │                     │           │        │        │ 9450-2c72fa706218   │
│ 3 │ remote_work_guide.d │ succeeded │      3 │ 0.40 s │ new document        │
│   │ ocx                 │           │        │        │ 360325b4-9ed8-4605- │
│   │                     │           │        │        │ a3bb-ec5f2d4be421   │
│ 4 │ travel_expense_poli │ succeeded │      3 │ 0.38 s │ new document        │
│   │ cy.docx             │           │        │        │ d7d516b4-17d1-4a2e- │
│   │                     │           │        │        │ 86c1-cb8007b53c3c   │
└───┴─────────────────────┴───────────┴────────┴────────┴─────────────────────┘
Succeeded  4 (4 indexed, 0 replaced)
Skipped    0
Failed     0
Ignored    0 (not PDF/DOCX)
Elapsed    1.83 s
```

</details>

<details>
<summary>Step 2: the other two searches (one with a filename filter)</summary>

```text
$ python search.py --query "How much can I spend on food while travelling?" --filename travel_expense_policy.docx --top-k 2
2 results for "How much can I spend on food while travelling?" in 'travel_expense_policy.docx' (top-k 2; searched 3 chunks in 1 document)

#1  similarity 0.6613  travel_expense_policy.docx
    Document d7d516b4-17d1-4a2e-86c1-cb8007b53c3c  |  chunk 1 (id 11)  |  strategy paragraph
┌─────────────────────────────────────────────────────────────────────────────┐
│ Meal Allowance                                                              │
│                                                                             │
│ A daily meal allowance of 45 euros applies on travel days. Alcohol is never │
│ reimbursed.                                                                 │
└─────────────────────────────────────────────────────────────────────────────┘

#2  similarity 0.5845  travel_expense_policy.docx
    Document d7d516b4-17d1-4a2e-86c1-cb8007b53c3c  |  chunk 0 (id 10)  |  strategy paragraph
┌─────────────────────────────────────────────────────────────────────────────┐
│ Booking Travel                                                              │
│                                                                             │
│ Book flights and hotels through the travel portal at least 14 days in       │
│ advance. Economy class is required for flights under six hours.             │
└─────────────────────────────────────────────────────────────────────────────┘

Elapsed 0.41 s. Similarity is 1 - cosine distance (higher is closer); results are the nearest chunks, not a guarantee of relevance.
```

`"Where can I charge my electric car?"` (top-k 3) returned
`office_facilities.docx` · *Parking* first (0.6408), then *Building Access*
(0.5469) and `remote_work_guide.docx` · *Working from Home* (0.5426).

</details>

<details>
<summary>Steps 3–5: duplicate skip, re-chunk with replace, delete</summary>

```text
$ python index_documents.py --file tests/fixtures/search_corpus/remote_work_guide.docx --strategy paragraph --chunk-size 200 --on-duplicate skip
Extracting text from remote_work_guide.docx...
Skipped 'remote_work_guide.docx': already indexed as 360325b4-9ed8-4605-a3bb-ec5f2d4be421. No changes were made.

$ python index_documents.py --file tests/fixtures/search_corpus/remote_work_guide.docx --strategy sentence --chunk-size 300 --on-duplicate replace
Extracting text from remote_work_guide.docx...
Generating embeddings for 2 chunks with gemini-embedding-001...
Saving to database...
Status       replaced existing document
File         remote_work_guide.docx
Document ID  360325b4-9ed8-4605-a3bb-ec5f2d4be421
Strategy     sentence
Chunk size   300 characters
Overlap      n/a
Chunks       2
Embeddings   2
Elapsed      0.50 s

$ python manage_documents.py --delete 360325b4-9ed8-4605-a3bb-ec5f2d4be421 --yes
Deleted document 360325b4-9ed8-4605-a3bb-ec5f2d4be421 ('remote_work_guide.docx') and its 2 chunks.
```

The skip made no Gemini call. The replace kept the document ID and swapped
its 3 `paragraph` chunks for 2 `sentence` chunks. `manage_documents.py --list`
then showed 4 documents and 11 chunks before the delete, and 3 documents and
9 chunks after it.

</details>

---

## Tests

```bash
pytest -m "not integration"   # unit tests: no database, no API key, no network
pytest -m integration         # PostgreSQL integration tests: needs `docker compose up -d`
pytest                        # both (integration tests skip if the database is unreachable)
```

Unit tests replace Gemini with a fake embedder. Integration tests use the
database in `POSTGRES_URL`, but they only write documents under pytest's
temporary directory, or into private temporary tables, so they never touch
your indexed documents. Live Gemini tests are opt-in because they use API
quota:

```bash
RUN_LIVE_GEMINI_TESTS=1 pytest -m live_gemini   # PowerShell: $env:RUN_LIVE_GEMINI_TESTS="1"; pytest -m live_gemini
```

**Latest results** (2026-11-25, Python 3.14.2 on Windows, PostgreSQL 16 + pgvector 0.8):

```text
Unit tests                         pytest -m "not integration"
  Passed:   515
  Failed:   0
  Skipped:  2      opt-in live Gemini tests

Integration tests                  pytest -m integration
  Passed:   32
  Failed:   0
  Skipped:  1      opt-in live search evaluation

Live Gemini tests                  RUN_LIVE_GEMINI_TESTS=1
  Embedding tests passed:          2 of 2
  Known-answer queries:            9
  Expected section ranked first:   9      similarity 0.6408 to 0.7508
```

---

## Project layout

```text
document-retrieval-pipeline/
├── index_documents.py           CLI: index a file or a folder
├── search.py                    CLI: semantic search
├── manage_documents.py          CLI: list and delete documents
│
├── src/
│   ├── indexing_service.py      one file: extract → chunk → dedupe → embed → store
│   ├── folder_indexing.py       folder discovery, one transaction per file
│   ├── search_service.py        query validation, embedding, ranked search
│   ├── document_manager.py      list and delete documents
│   │
│   ├── extractors.py            PDF (pypdf) and DOCX (python-docx) text extraction
│   ├── text_normalization.py    conservative cleaning and table-of-contents removal
│   ├── chunking.py              overlap · sentence · paragraph strategies
│   ├── duplicate_detector.py    path, file-hash and content-hash matching
│   ├── embeddings.py            Gemini adapter: batching, token checks, rate limits
│   ├── database.py              PostgreSQL + pgvector repository
│   │
│   ├── config.py                .env loading and validation, model constants
│   ├── exceptions.py            typed application errors
│   ├── models.py                shared data models
│   └── terminal.py              shared Rich console helpers (presentation only)
│
├── db/init.sql                  schema: documents, document_chunks, pgvector
├── docker-compose.yml           PostgreSQL 16 + pgvector (database only)
├── requirements.txt
├── LICENSE                      MIT
├── .env.example                 configuration template (copy to .env)
│
├── tests/
│   ├── test_*.py                unit and integration tests
│   ├── fakes.py                 fake embedder and store (no network, no DB)
│   ├── fixtures/                synthetic PDF/DOCX files
│   │   └── search_corpus/       the four demo documents
│   └── tal/preview_chunks.py    preview chunk counts locally, no API calls
│
└── docs/                        specification, roadmap, CLI reference
```

| Document | What's in it |
|---|---|
| [PROJECT_SPEC.md](docs/PROJECT_SPEC.md) | Agreed requirements, schema, and design decisions |
| [ROADMAP.md](docs/ROADMAP.md) | Milestones, acceptance criteria, and verification notes |
| [CLI_REFERENCE.md](docs/CLI_REFERENCE.md) | Every option, exit code, and error message |

---

## Limitations

- **No OCR for scanned PDFs.** Image-only PDFs are rejected with a clear message.
- **DOCX headers, footers, and embedded objects are not extracted.** Body paragraphs and tables are; text boxes, footnotes, images, and charts are not.
- **Sentence splitting is heuristic-based.** It is rule-based and English-oriented, so unusual abbreviations or lower-case sentence starts can merge sentences.
- **Gemini API usage is subject to quotas and external service availability.** Every chunk and every query is one request (the free tier allows 1,000 per day), indexing needs an internet connection, and chunk text and queries leave your machine.
- **Search returns nearest chunks, not generated answers.** There is no LLM answer step and no relevance threshold; the top *k* chunks are always shown.
- **Exact duplicates only.** Matching uses the path, the file hash, and the extracted-text hash; near-duplicates are not detected.
- **One active chunking strategy per file.** Re-indexing with other settings replaces the previous chunks.
- **PDF text quality varies.** Multi-column layouts can interleave, typographic ligatures (`ﬁ`) and line-break hyphens are kept, and page numbers are PDF page positions rather than printed page labels.
- **Table-of-contents removal is heuristic.** It errs toward keeping text:
  - It is skipped for a ToC printed after the PDF's front matter, and for ToC lines with no dot leader.
  - The first line of a ToC title that wraps onto two lines is left behind, as is an entry whose page number is glued to the next word (`Information....5In`).
  - Inside the front matter, a run of 3+ dotted lines ending in increasing integers (e.g. a dotted price list) would be treated as a ToC and removed.
- **Some short chunks remain.** `--chunk-size` is a hard maximum, so a short running footer or heading sitting between a full chunk and an oversized paragraph stays a chunk of its own. A divider page with a title under 50 characters is not indexed.

Future improvements: OCR, cleaner PDF text extraction, an embedding cache so
retries don't spend quota twice, an HNSW index for larger collections, and
hybrid keyword + vector search with reranking.

---

## License

[MIT](LICENSE) © 2026 Tal Zigelnik. The license covers this project's code and
synthetic test documents. `tests/tal/pymanual.pdf` is the *Python Reference
Manual, Release 2.1.1*, © Python Software Foundation, included as public
sample data under its own license.
