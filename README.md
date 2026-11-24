# Document Indexing & Retrieval Pipeline

A local, single-user Python CLI that indexes PDF/DOCX files, generates embeddings
with Google's `gemini-embedding-001`, stores them in PostgreSQL + pgvector, and
performs semantic search.

> **Status:** Milestones 0-2 (foundation, extraction/chunking, Gemini embedding
> adapter); there is no indexing or search CLI yet. The full README, including
> usage examples and sample output, is written in Milestone 6. See
> [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) and [docs/ROADMAP.md](docs/ROADMAP.md).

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

## Tests

```bash
pytest                      # unit tests + integration tests (skipped if the DB is unavailable)
pytest -m "not integration" # unit tests only; no database or Gemini key needed
pytest -m integration       # database integration tests; requires `docker compose up -d`
```

Unit tests never call the Gemini API; the embedding client is mocked. Optional
live tests send a few short synthetic texts to the real Gemini API (uses API
quota) and are skipped unless explicitly enabled:

```bash
RUN_LIVE_GEMINI_TESTS=1 pytest -m live_gemini      # PowerShell: $env:RUN_LIVE_GEMINI_TESTS="1"; pytest -m live_gemini
```
