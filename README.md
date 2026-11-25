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
