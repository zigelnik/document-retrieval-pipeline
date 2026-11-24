-- Initial schema for the document retrieval pipeline.
--
-- Mounted into /docker-entrypoint-initdb.d by docker-compose.yml, so PostgreSQL
-- runs it automatically only when the data volume is first initialized.
-- Every statement is idempotent (IF NOT EXISTS), so it can also be applied
-- manually to an existing database:
--   docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < db/init.sql
-- Changing this file does not migrate an existing volume automatically.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY,
    filename TEXT NOT NULL,
    source_path TEXT NOT NULL UNIQUE,
    file_hash CHAR(64) NOT NULL,
    content_hash CHAR(64) NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes >= 0),
    split_strategy TEXT NOT NULL
        CHECK (split_strategy IN ('overlap', 'sentence', 'paragraph')),
    chunk_size INTEGER NOT NULL CHECK (chunk_size > 0),
    overlap INTEGER NOT NULL DEFAULT 0 CHECK (overlap >= 0),
    embedding_model TEXT NOT NULL,
    embedding_dimensions INTEGER NOT NULL CHECK (embedding_dimensions = 768),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (overlap < chunk_size)
);

CREATE INDEX IF NOT EXISTS idx_documents_file_hash
    ON documents (file_hash);

CREATE INDEX IF NOT EXISTS idx_documents_content_hash
    ON documents (content_hash);

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    chunk_text TEXT NOT NULL CHECK (BTRIM(chunk_text) <> ''),
    embedding VECTOR(768) NOT NULL,
    filename TEXT NOT NULL,
    split_strategy TEXT NOT NULL
        CHECK (split_strategy IN ('overlap', 'sentence', 'paragraph')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    page_number INTEGER NULL CHECK (page_number IS NULL OR page_number > 0),
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id
    ON document_chunks (document_id);
