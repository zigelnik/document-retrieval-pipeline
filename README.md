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
| `POSTGRES_URL` | Connection URL used by the app, e.g. `postgresql://document_app:PASSWORD@localhost:5432/document_retrieval`. Its user, password, database and port must match the values below. |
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
