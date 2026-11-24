# Document Indexing & Retrieval Pipeline

A local, single-user Python CLI that indexes PDF/DOCX files, generates embeddings
with Google's `gemini-embedding-001`, stores them in PostgreSQL + pgvector, and
performs semantic search.

> **Status:** Milestones 0-4 (foundation, extraction/chunking, Gemini embedding
> adapter, persistence and single-file indexing, semantic search). Document
> management and folder indexing come in Milestone 5.
> The full README, including usage examples and sample output, is written in
> Milestone 6. See [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) and
> [docs/ROADMAP.md](docs/ROADMAP.md).

> **Data flow note:** This is not a fully local pipeline. Extracted document
> chunks and search query text are sent to Google's Gemini API to generate
> embeddings. Use synthetic or public sample documents.

## Development setup

Prerequisites: Python 3.11+, Docker with Docker Compose.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env    # then set GEMINI_API_KEY and a real POSTGRES_PASSWORD
                        # (keep POSTGRES_URL's password in sync)
```

## Database

```bash
docker compose up -d        # start PostgreSQL + pgvector (waits on pg_isready health check)
python -m src.database      # verify connectivity, pgvector, and schema tables
docker compose down         # stop (data is kept in the postgres_data volume)
```

`db/init.sql` runs automatically only when the data volume is first created.
It is idempotent, so it can be re-applied to an existing database:

```bash
docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < db/init.sql
```

`docker compose down -v` deletes the volume and all indexed data. Use it only
for disposable development data.

## Index a document

```bash
python index_documents.py --file ./path/to/example.pdf --strategy paragraph
python index_documents.py --file ./path/to/example.pdf --strategy overlap --chunk-size 1000 --overlap 200
python index_documents.py --file ./path/to/example.docx --strategy sentence --on-duplicate replace
python index_documents.py --help
```

If the file is already indexed (same path, identical bytes, or identical
normalized text), `--on-duplicate` decides: `ask` (default; needs an
interactive terminal), `skip`, `replace`, or `cancel`. When several stored
documents match, select the one to replace with `--replace-id <UUID>`.

See [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) for every option, duplicate
action, exit code, and error message.

## Search

```bash
python search.py --query "login issue"
python search.py --query "How do I reset a password?" --top-k 10
python search.py --query "VPN connection failure" --filename troubleshooting.docx
```

The query is embedded with Gemini (`RETRIEVAL_QUERY`, same model and 768
dimensions as the indexed chunks) and compared with every indexed chunk by
cosine distance in pgvector. `--top-k` is 1-100 (default 5); `--filename`
restricts the search to documents with that stored filename (case-insensitive
exact match). Each result shows its **cosine similarity** (`1 - cosine
distance`; higher is closer), filename, page (PDF), document ID, chunk index
and ID, strategy, and the chunk text. There is no similarity threshold: results
are the nearest chunks, not a guarantee of relevance. If nothing is indexed (or
nothing has the given filename) a message is printed and the query is not sent
to Gemini.

## Tests

```bash
pytest                      # unit tests + integration tests (skipped if the DB is unavailable)
pytest -m "not integration" # unit tests only; no database or Gemini key needed
pytest -m integration       # database integration tests; requires `docker compose up -d`
```

Integration tests use the database configured by `POSTGRES_URL`. Indexing
tests only create documents under the pytest temporary directory and delete
them after each test; search tests run on private temporary copies of the
tables, so they never read or change existing documents.

Unit tests never call the Gemini API; the embedding client is mocked. Optional
live tests send a few short synthetic texts to the real Gemini API (uses API
quota) and are skipped unless explicitly enabled:

```bash
RUN_LIVE_GEMINI_TESTS=1 pytest -m live_gemini      # PowerShell: $env:RUN_LIVE_GEMINI_TESTS="1"; pytest -m live_gemini
```

The live tests include a known-answer search evaluation
(`tests/test_search_live.py`, which also needs the database): it indexes the
synthetic corpus in `tests/fixtures/search_corpus/` and checks that nine
paraphrased queries each rank the expected section first.
