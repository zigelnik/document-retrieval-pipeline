# Agent Instructions

These instructions apply to every coding task in this repository.

## Read before changing code

1. Read `docs/PROJECT_SPEC.md` for the agreed product behavior, architecture, schema, and technical constraints.
2. Read `docs/ROADMAP.md` and identify the current milestone.
3. Implement **only the milestone explicitly requested**. Do not start later milestones or add unrelated features.

## Project principles

- Build a small, local, single-user Python CLI application.
- Keep the implementation modular, understandable, and easy to demonstrate.
- Prefer the Python standard library where practical. Add a dependency only when it provides clear value.
- Do not introduce LangChain, LangGraph, a web server, a GUI, queues, microservices, or another vector database.
- Keep CLI presentation separate from business logic. CLI scripts should call services; they should not contain extraction, chunking, embedding, or SQL implementation logic.
- Keep document extraction, chunking, embedding, persistence, search, duplicate detection, and document management in separate modules.
- Use type hints, focused functions, clear names, and useful docstrings for public interfaces.
- Do not add abstractions that are not needed by the current requirements.

## Data and security rules

- Never hardcode API keys, database passwords, or connection strings.
- Never print secrets, environment variable values, full connection URLs, or request headers containing credentials.
- `.env` must remain untracked. Update `.env.example` when configuration changes.
- Gemini is a cloud API: extracted document chunks and search query text are sent to Google for embedding. Do not describe the pipeline as fully local.
- Use synthetic or public sample documents for the take-home demonstration. Do not add an application-level approval flag or block normal embedding calls behind a second consent setting; the assignment explicitly requires real Gemini API integration.
- Document clearly that document chunks and search queries are sent to Google's Gemini API for embedding.
- Use parameterized SQL for every query. Never build SQL by interpolating user-controlled values.
- Do not log full document text by default. Show filenames, counts, durations, and concise error messages instead.

## Reliability rules

- Validate all user input at the CLI/service boundary.
- Use explicit application exceptions from `exceptions.py`; convert them into concise, non-secret CLI messages.
- Do not silently truncate embedding input. Ensure each text is within the Gemini model's token limit before embedding.
- Use the same embedding model and dimensions for indexed chunks and search queries.
- Generate and validate all embeddings for a document before modifying its existing database records.
- Insert or replace a document and all its chunks in a single database transaction. Roll back on failure.
- In folder indexing, process documents independently: one failed file must not prevent other files from being attempted.
- A document has one active indexed representation in the MVP. Reindexing with another chunking strategy replaces the current chunks after explicit confirmation; do not mix strategies for the same source document in default search.
- Never automatically replace a document based only on a near-duplicate similarity score.

## Testing rules

- Add or update tests with every implementation change.
- Unit tests must not require a live Gemini API key or make network calls. Inject or mock the embedding client.
- Keep pure functions pure where possible, especially text normalization and chunking.
- Run the relevant tests after each change and the full suite before declaring a milestone complete.
- Integration tests may require the local Docker Compose database and must be clearly marked/documented.

## Milestone completion report

At the end of each milestone:

1. List files created or changed.
2. State the commands/tests run and their results.
3. State which acceptance criteria are met and which are not.
4. Disclose assumptions, limitations, and unresolved issues.
5. Update the status in `docs/ROADMAP.md`.
6. Do not claim success for checks that were not actually run.
