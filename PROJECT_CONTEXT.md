# ChronoGraph — Project Context for Code & Architecture Review

> **Status Snapshot**: Code-complete Python backend, Neo4j ingestion pipeline, Airflow DAG, and evaluation harness (`101 passed in 2.41s` under `python -m pytest -q` using injected fakes/stubs where live packages are absent). Live Neo4j, Ollama, OpenAI, and generated pipeline artifacts (`data/triples_raw.json`, `data/triples_clean.json`, `results.json`) have not yet been run/populated in the current environment.

---

## 1. Purpose & Domain

**ChronoGraph** (`chronograph` v0.1.0 in [`pyproject.toml`](pyproject.toml)) is a **Temporal GraphRAG system for enterprise forensics**. Given workplace records across Slack, Git, and Jira (`data/mock/`), it:

1. **Extracts** time-stamped entity relationships (`Person`, `Technology`, `Team`, `Decision`) via local Ollama (`llama3`, JSON mode).
2. **Validates & canonicalises** entity names (e.g., `Google Cloud` -> `GCP`, `Amazon Web Services` -> `AWS`, first names -> full engineer names) and deduplicates triples.
3. **Loads** events idempotently into **Neo4j 5** with `datetime` timestamps on every edge and `Document` provenance nodes keyed by `source_id`.
4. **Summarises** `(technology, YYYY-MM)` clusters into `Community` nodes (`-[:COVERS]->(:Document)`) for large query windows.
5. **Serves** forensic timeline Q&A via **FastAPI** using intent detection, read-only Cypher queries, session memory, cited GPT-4o narratives (`[source_id]` tags checked against retrieved events), and graph visualisation payloads.

---

## 2. Tech Stack & Runtime Dependencies

Declared in [`requirements.txt`](requirements.txt), [`pyproject.toml`](pyproject.toml), and [`docker-compose.yml`](docker-compose.yml):

| Layer | Technology / Library | Notes |
|---|---|---|
| Language | Python `>=3.10` | Tested on Python 3.14 (`pytest-9.1.1`) |
| Graph DB | Neo4j 5 (`neo4j` official driver) | Ports `7474` (HTTP), `7687` (Bolt) |
| Extraction & Summary LLM | `llama-index` / `llama-index-llms-ollama` (`llama3`) | `json_mode=True` for extraction |
| Query Intent & Narrative LLM | `langchain` / `langchain-openai` (`gpt-4o`) | `json_mode=True` for intent, prose + `[source_id]` citations for answers |
| API Server | `fastapi`, `uvicorn`, `pydantic` | CORS allowed only for `http://localhost:3000` |
| Orchestration | Apache Airflow (`DAG` + `PythonOperator`) | Daily DAG in `pipeline/dags/` (Linux/macOS/WSL2) |
| Config & Testing | `python-dotenv`, `pytest`, `httpx` | `pythonpath = ["."]`, `testpaths = ["tests"]` |

**Environment Variables** ([`.env.example`](.env.example) / [`config.py`](config.py)):
- `NEO4J_URI` (default `bolt://localhost:7687`), `NEO4J_USER` (default `neo4j`), `NEO4J_PASSWORD`
- Optional read-only credentials: `NEO4J_READONLY_USER`, `NEO4J_READONLY_PASSWORD` (fall back to `NEO4J_USER` / `NEO4J_PASSWORD` when `NEO4J_READONLY_USER` is unset/empty)
- `OLLAMA_BASE_URL` (default `http://localhost:11434`)
- `OPENAI_API_KEY`

---

## 3. Repository Map

```text
ChronoGraph/
├── config.py                         # Settings dataclass + load_settings() via python-dotenv
├── db.py                             # get_driver() (RW) & get_readonly_driver() (RO)
├── docker-compose.yml                # Neo4j 5 container (ports 7474, 7687)
├── run_pipeline.py                   # CLI orchestrating extract -> validate -> load
├── requirements.txt / pyproject.toml # Dependencies and pytest config
├── data/
│   ├── mock/
│   │   ├── slack.json                # 110 Slack messages (2022–2023 AWS -> GCP debate/migration)
│   │   ├── git.json                  # 45 Git commit records
│   │   └── jira.json                 # 45 Jira ticket records
│   ├── labelled_sample.json          # 30 hand-labelled mock records (24 signal, 6 noise)
│   └── test_questions.json           # 16 forensic QA benchmarks (q01–q16)
├── pipeline/
│   ├── extract/
│   │   ├── extract.py                # Ollama llama3 prompt, JSON retry, metadata overwrite
│   │   └── run_extraction.py         # Batch extractor writing data/triples_raw.json
│   ├── validate/
│   │   ├── validate_mock.py          # Schema/chronology validator for data/mock/*.json
│   │   ├── aliases.py                # ALIASES map (44 variants) + normalise()
│   │   └── validate.py               # validate_triples() -> clean + rejected with reasons
│   ├── load/
│   │   ├── schema.py                 # 5 uniqueness constraints + 6 r.timestamp indexes
│   │   └── loader.py                 # Per-relation Cypher MERGE templates keyed on source_id
│   ├── summarise/
│   │   └── summarise.py              # Groups edges by (technology, month) -> Community nodes
│   └── dags/
│       └── chronograph_pipeline.py   # Airflow DAG: ingest >> extract >> load (@daily)
├── backend/
│   └── app/
│       ├── main.py                   # FastAPI app (/health, /source/{id}, /subgraph, /chat)
│       ├── retrieval.py              # detect_intent(), validate_cypher(), INTENT_QUERIES, retrieve()
│       ├── narrative.py              # GPT-4o narrative prompt, extract_citations(), check_citations()
│       ├── memory.py                 # Thread-safe in-memory SessionMemory by session_id
│       ├── llm.py                    # Shared ChatOpenAI factory & invoke_llm_text()
│       └── timestamps.py             # ISO 8601 + Neo4j DateTime serialisation/sorting helpers
└── tests/
    ├── evaluate.py                   # End-to-end /chat + extraction benchmark script -> results.json
    └── test_*.py                     # 15 pytest suites (101 tests total)
```

---

## 4. Core Architecture & Data Flows

### A. Ingestion Pipeline (`extract -> validate -> load -> summarise`)

1. **Mock Dataset Schema** ([`pipeline/validate/validate_mock.py`](pipeline/validate/validate_mock.py)):
   - 200 records across `slack.json` (110), `git.json` (45), `jira.json` (45) with `{id, source, author, timestamp, url, text}`.
   - Narrative spans Jan 2022–Dec 2023 AWS-to-GCP debate and migration across 5 engineers (`Priya Nair`, `Arjun Mehta`, `Elena Rostova`, `Marcus Chen`, `Sofia Alvarez`), `Priya Nair` changing stance from opponent to advocate, `ADR-2023-06`, commits, Jira tickets, and ~20% noise messages.
2. **Extraction** ([`pipeline/extract/extract.py`](pipeline/extract/extract.py)):
   - Prompts Ollama `llama3` (`json_mode=True`) to extract triples strictly from text, using the record `author` as subject for self-stated opinions/actions, returning `{"triples": []}` when unsure.
   - `timestamp` and `source_id` are never trusted from model output — `_attach_record_metadata()` overwrites both from the source record.
   - Retries once with `_STRICT_SUFFIX` on invalid JSON; logs and returns `[]` if retry also fails.
3. **Validation & Alias Normalisation** ([`pipeline/validate/validate.py`](pipeline/validate/validate.py), [`aliases.py`](pipeline/validate/aliases.py)):
   - `ALLOWED_RELATIONS`: `ADVOCATED_FOR`, `ARGUED_AGAINST`, `COMMITTED_CODE`, `PROPOSED`, `APPROVED`, `MENTIONED`.
   - `validate.py` `ALLOWED_ENTITY_TYPES`: `Person`, `Technology`, `Team`, `Decision`, `Document`.
   - Normalises names via case-insensitive whitespace-collapsed lookup (`normalise()`), validates ISO 8601 timestamps, deduplicates on `(subject, subject_type, relation, object, object_type, source_id)`, returns `(valid_triples, rejected_triples)`.
4. **Idempotent Neo4j Loading** ([`pipeline/load/schema.py`](pipeline/load/schema.py), [`loader.py`](pipeline/load/loader.py)):
   - Constraints: `Person.name`, `Technology.name`, `Team.name`, `Document.id`, `Decision.id`.
   - Indexes: timestamp index on `r.timestamp` for each of the 6 allowed relations.
   - Selects a static Cypher template per relation from `RELATION_TEMPLATES`, `MERGE`s `(s)-[r {source_id}]->(o)`, sets `r.timestamp = datetime($timestamp)`, `MERGE`s `(doc:Document {id: $source_id})`, and creates `(doc)-[:MENTIONED {source_id}]->(s/o)` provenance edges.
5. **Community Summarisation** ([`pipeline/summarise/summarise.py`](pipeline/summarise/summarise.py)):
   - Fetches non-`Document`/non-`Community` timestamped edges, groups by `(technology, YYYY-MM)`, prompts LLM with `"Summarise these events in one paragraph, keeping the main people and the order of events"` (falls back deterministically on empty output), and upserts `Community {id: "community-<slug>-<YYYY-MM>"}` linked via `(c)-[:COVERS {source_id}]->(d:Document)`.

---

### B. Query & Chat Request Lifecycle (`POST /chat`)

Defined across [`backend/app/main.py`](backend/app/main.py), [`retrieval.py`](backend/app/retrieval.py), [`narrative.py`](backend/app/narrative.py), and [`memory.py`](backend/app/memory.py):

1. **Intent Detection & Follow-up Resolution**:
   - `_resolve_chat_intent()` calls `detect_intent(question)` (GPT-4o JSON mode -> `{intent, entities, start_date, end_date}`), normalising entities through `aliases.normalise()`.
   - If the intent LLM errors, `_fallback_intent()` extracts known aliases/years via regex.
   - For follow-up questions (e.g., `"Who disagreed?"` returning empty `entities` or `null` dates), stored `SessionContext` values from `SessionMemory` are carried forward.
2. **Temporal Retrieval & Safety Guard**:
   - Uses read-only driver (`get_readonly_driver()`) and selects a parameterised query from `INTENT_QUERIES` (`why`, `who`, `timeline`, `summary`), all filtering by `($start_date, $end_date)` and ending with `ORDER BY r.timestamp`.
   - `validate_cypher()` rejects empty queries, multi-statement `;` chains, and forbidden write/procedure keywords (`CREATE`, `MERGE`, `DELETE`, `SET`, `REMOVE`, `DROP`, `CALL`, `LOAD CSV`) even when wrapped in markdown fences.
3. **Result Scaling & Session Update**:
   - `chat()` requests up to `event_limit + 1` events (`DEFAULT_CHAT_EVENT_LIMIT = 25`), slices `limited_events`, and saves `(entities, start_date, end_date, limited_events)` to `SessionMemory`.
   - If `len(all_events) > event_limit`, queries `fetch_community_summaries()` as compact narrative context while keeping raw `limited_events` for output/graph/citation checks.
4. **Narrative & Citation Verification**:
   - `generate_narrative()` prompts GPT-4o to write chronologically using only the supplied events and cite `[source_id]` after each factual sentence.
   - `extract_citations()` collects bracketed `[source_id]` tokens (ignoring markdown links `[label](url)`); `check_citations()` returns any cited ID missing from `citation_reference_events` (`source_id` or `source_ids`) in `invalid_citations`.
   - Empty event sets return `EMPTY_RESULTS_ANSWER`; narrative/intent LLM exceptions degrade gracefully to `LLM_FAILURE_ANSWER` + raw `events` + `graph` without crashing.

---

## 5. FastAPI Endpoints & Response Contracts

| Endpoint | Query / Body | Response Model | Auth / Driver |
|---|---|---|---|
| `GET /health` | — | `HealthResponse` (`200` or `503`) | `get_readonly_driver()` (`RETURN 1 AS ok`) |
| `GET /source/{source_id}` | path `source_id` | `SourceResponse` (`source_id`, `author`, `timestamp`, `text`, `url`; `404` if missing) | `get_readonly_driver()` |
| `GET /subgraph` | `entities` (repeatable or comma-separated), optional ISO `start`, `end` | `SubgraphResponse` (`nodes`, chronological `edges`; `422` on bad entities/dates) | `get_readonly_driver()` |
| `POST /chat` | `{question, session_id="default"}` | `ChatResponse` (`answer`, `events`, `graph`, `citations`, `invalid_citations`) | `get_readonly_driver()` + DI overrides |

Dependency-injection hooks in `backend/app/main.py`: `get_db_driver`, `get_session_memory`, `get_intent_llm`, `get_narrative_llm`, `get_chat_event_limit`.

---

## 6. Known Gaps & Specific Focus Areas for Review

These items are directly observable in the codebase and worth examining during a review:

1. **`Document` Metadata Mismatch (`loader.py` vs `GET /source/{source_id}`)**:
   - [`pipeline/load/loader.py`](pipeline/load/loader.py) creates `Document` nodes with only `{id: $source_id}` and `doc.timestamp = datetime($timestamp)`. Triples do not include `author`, `text`, or `url`.
   - [`backend/app/main.py`](backend/app/main.py) (`SOURCE_QUERY`) queries `d.author`, `d.timestamp`, `d.text`, `d.url` on `:Document`. Unless raw source records (`data/mock/*.json`) are separately synced onto `:Document` nodes, `/source/{source_id}` returns `author=None`, `text=None`, `url=None`.
2. **Entity Type / Label Consistency**:
   - `extract.py` permits 4 entity types (`Person`, `Technology`, `Team`, `Decision`), while `validate.py` permits 5 (adding `Document`).
   - `_build_graph_from_events()` in `backend/app/main.py` infers node types heuristically (`Decision` if relation in `("PROPOSED", "APPROVED")` or prefix `"ADR-"`, `Team` only if `person == "Platform"`, else `Person`/`Technology`) rather than preserving Neo4j node labels in `retrieve()`.
3. **`/subgraph` vs `/chat` Provenance Filtering**:
   - `INTENT_QUERIES` (`timeline`, `summary`) in `retrieval.py` exclude `:Document` sources (`NOT p:Document`), whereas `SUBGRAPH_QUERY` in `main.py` matches `(a)-[r]->(b)` without excluding `:Document`, so `GET /subgraph` will return `(Document)-[:MENTIONED]->(Entity)` provenance edges alongside semantic edges.
4. **Community Query Entity Property Check (`retrieval.py`)**:
   - `COMMUNITY_SUMMARY_QUERY` filters `any(e IN $entities WHERE e IN coalesce(c.entities, []) OR coalesce(c.topic, '') CONTAINS e)`. Substring `CONTAINS` could false-match short names (e.g., `"S3"` or `"UI"`) if `c.topic` contains another token, and `POST /chat` falls back cleanly only when `communities` exist in Neo4j.
5. **In-Memory Session Lifecycle (`memory.py`)**:
   - `SessionMemory` stores context in a local process dictionary with no TTL/eviction and inherits previous `entities` unconditionally when `detect_intent()` returns `[]`, meaning an explicit topic switch that extracts zero entities reuses prior entities.
6. **Airflow & Windows Compatibility**:
   - [`pipeline/dags/chronograph_pipeline.py`](pipeline/dags/chronograph_pipeline.py) top-level imports `from airflow import DAG` (not runnable directly on bare Windows; documented in [`README.md`](README.md) for WSL2/Linux/macOS). Also note `ingest()` writes `data/staged/records.json` as a single list file, which `run_extraction()` reads when `staged_dir` contains only `records.json`.
7. **Evaluation Script & Mock Test Coverage**:
   - [`tests/evaluate.py`](tests/evaluate.py) uses `httpx` against live `/chat` (`http://localhost:8000`) and defaults to Ollama `llama3` extraction unless `--predictions <json>` or `--skip-extraction` is passed. All 101 pytest unit/integration tests pass without external Neo4j/Ollama/OpenAI services because drivers/LLMs are mocked or overridden.

---

## 7. Common Commands

```bash
# Run full unit/integration test suite (uses stubs/fakes when neo4j/LLMs absent)
python -m pytest -v

# Validate mock dataset schema & chronology (200 records)
python -m pipeline.validate.validate_mock

# Start Neo4j 5 locally
docker compose up -d

# Initialise Neo4j schema & run full pipeline (requires Ollama + Neo4j + .env)
python run_pipeline.py

# Generate monthly technology Community summaries in Neo4j
python -m pipeline.summarise.summarise

# Start FastAPI server (requires neo4j, langchain-openai, .env)
uvicorn backend.app.main:app --reload --port 8000

# Run end-to-end evaluation -> results.json (or pass --predictions data/triples_raw.json)
python tests/evaluate.py
```
