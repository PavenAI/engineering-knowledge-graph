# Engineering Knowledge Graph for Fusion Research

A production-grade RAG platform that ingests fusion physics literature, extracts structured knowledge using LLMs, builds a queryable knowledge graph, and enables semantic search — designed for stellarator engineering teams.

## Why This Matters for Stellarator Development

Stellarator design is uniquely knowledge-intensive. A single configuration optimization involves VMEC equilibria, DKES transport calculations, CAS3D stability analyses, and trade-offs between coil complexity, effective ripple, and bootstrap current. This knowledge is scattered across papers, simulation outputs, and institutional memory.

This platform turns that scattered knowledge into a connected, searchable graph:

- **Ingest** technical documents (papers, design notes, experimental reports)
- **Extract** domain-specific entities: optimization approaches, computational tools, materials, design metrics — not just generic "concepts"
- **Connect** entities through physics-meaningful relationships: `optimizes_for`, `enables`, `constrains`, `trades_off_against`
- **Query** using natural language, with answers grounded in retrieved documents and graph context

### Example

```
Q: "How do permanent magnets simplify stellarator coil design?"
```

The system retrieves relevant document chunks, traverses the knowledge graph to find connected entities (permanent magnets → enables → stellarator, permanent magnets → trades_off_against → superconducting magnets), and synthesizes a grounded answer with source attribution.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────────┐
│  Documents   │────▶│  Ingestion   │────▶│  Text Chunking   │
│  (PDF/TXT)   │     │  Pipeline    │     │  (overlap-based) │
└─────────────┘     └──────────────┘     └────────┬─────────┘
                                                   │
                                                   ▼
                                         ┌──────────────────┐
                                         │   LLM Extraction  │
                                         │  (Vertex AI /     │
                                         │   Gemini)         │
                                         └───────┬──────────┘
                                                  │
                                    ┌─────────────┼─────────────┐
                                    ▼                           ▼
                          ┌──────────────────┐       ┌──────────────────┐
                          │  Knowledge Graph  │       │   Vector Store    │
                          │  (Neo4j)          │       │   (ChromaDB)      │
                          └────────┬─────────┘       └────────┬─────────┘
                                   │                          │
                                   ▼                          ▼
                          ┌──────────────────────────────────────────┐
                          │          RAG Query Engine                 │
                          │   Vector Search + Graph Context + LLM    │
                          └───────────────────┬──────────────────────┘
                                              │
                              ┌───────────────┼───────────────┐
                              ▼               ▼               ▼
                       ┌───────────┐   ┌───────────┐   ┌────────────┐
                       │ REST API  │   │ Streamlit  │   │ Slack Bot  │
                       │ (FastAPI) │   │ Dashboard  │   │ + MCP      │
                       └───────────┘   └───────────┘   └────────────┘
```

### 6-Step Query Pipeline

1. **Query Expansion** — Domain-aware synonym expansion (e.g., "QI" → "quasi-isodynamic") with 30+ fusion-specific synonym mappings
2. **Hybrid Retrieval** — Reciprocal Rank Fusion of semantic (ChromaDB) and keyword (BM25) search
3. **Cross-Encoder Re-ranking** — Re-scores candidates against the original question using MS MARCO MiniLM
4. **Score Thresholding** — Filters low-relevance results with configurable thresholds
5. **Graph Context Retrieval** — 2-hop neighborhood traversal in Neo4j for each extracted entity
6. **LLM Synthesis** — Vertex AI Gemini generates answers grounded in retrieved context

### Domain-Aware Entity Extraction

The extraction pipeline recognizes 11 entity types tuned for fusion engineering:

| Type | Examples |
|------|----------|
| `device` | Wendelstein 7-X, ITER, HSX |
| `optimization_approach` | Quasi-isodynamic, quasi-axisymmetric |
| `computational_tool` | VMEC, DKES, STELLOPT, FIELDOPT |
| `material` | REBCO, NbTi, Nb3Sn, permanent magnets |
| `design_metric` | Effective ripple, bootstrap current fraction |
| `parameter` | Magnetic field strength, plasma beta |
| `concept` | Neoclassical transport, MHD stability |
| `experiment` | Confinement experiments, long-pulse demonstrations |
| `equation` | Grad-Shafranov, drift kinetic equation |

Entity extraction includes **confidence scoring** (0–1) and **alias normalization** (W7-X, w7x, Wendelstein all resolve to "wendelstein 7-x").

16 relationship types capture physics-meaningful connections:

`tests` · `improves` · `depends_on` · `derived_from` · `related_to` · `uses` · `measures` · `describes` · `optimizes_for` · `enables` · `constrains` · `trades_off_against` · `computes` · `validates`

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11 |
| LLM / Embeddings | Vertex AI (Gemini, text-embedding-004) |
| Graph Database | Neo4j |
| Vector Database | ChromaDB |
| REST API | FastAPI |
| Agent Orchestration | LangGraph (conditional routing, checkpointing) |
| Visualization | Streamlit + PyVis |
| Containerization | Docker |
| Deployment | Google Cloud Run |
| Local Fallback | sentence-transformers (all-MiniLM-L6-v2) |

## Quick Start

### Option 1: Docker Compose (recommended)

```bash
cd engineering-knowledge-graph
docker-compose up --build
```

This starts:
- **Neo4j** on `localhost:7474` (browser) / `localhost:7687` (bolt)
- **API** on `localhost:3005`

### Option 2: Local Development

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Neo4j (Docker)
docker run -d --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/password \
  neo4j:5-community

# 3. Configure environment
cp .env.example .env
# Edit .env with your settings

# 4. Start the API
uvicorn src.api.main:app --reload --port 3005

# 5. (Optional) Start the Streamlit dashboard
streamlit run src/app/streamlit_app.py
```

### Vertex AI Setup (optional)

```bash
gcloud auth application-default login
export USE_VERTEX_AI=true
export GCP_PROJECT_ID=your-project-id
export GCP_REGION=europe-west1
```

## Interfaces

This platform exposes four interfaces:

1. **REST API** (FastAPI) — Programmatic access: `/ingest`, `/query`, `/graph`, `/graph/search`, `/health`
2. **Streamlit Dashboard** — Interactive graph visualization, Q&A, entity explorer, ingestion activity
3. **Slack Bot** — `/kg query`, `/kg search`, `/kg stats` commands + auto-ingestion from shared files
4. **MCP Server** — Connect to Claude Desktop for conversational knowledge graph access

## API Usage

```bash
# Health check
curl http://localhost:3005/health

# Ingest documents
curl -X POST "http://localhost:3005/ingest"

# Upload files directly
curl -X POST "http://localhost:3005/ingest" \
  -F "files=@paper.pdf" \
  -F "files=@notes.txt"

# Query the knowledge graph
curl "http://localhost:3005/query?q=What+experiments+relate+to+plasma+confinement"

# Search for specific entities
curl "http://localhost:3005/graph/search?q=stellarator"
```

## Design Decisions

### Why a Knowledge Graph, Not Just Vector Search?

Vector search alone finds *similar* text. A knowledge graph captures *relationships*. When someone asks "What constrains the coil design for a QI stellarator?", the graph can traverse from `quasi-isodynamic → requires → complex 3D coils → constrains → manufacturing precision` in ways that pure retrieval cannot.

### Why LangGraph for Orchestration?

The ingestion pipeline uses LangGraph (not a sequential script) because:
- **Conditional routing**: LLM extraction vs. local fallback based on availability
- **Checkpointing**: Resume interrupted ingestion runs
- **Observability**: Each node logs its inputs/outputs for debugging

### Why Dual-Mode (Cloud + Local)?

Every LLM call (extraction, query expansion, reasoning) has a local fallback:
- Development works without cloud credentials
- Tests run without network access
- CI/CD pipelines don't need GCP service accounts

### Security

- CORS origin whitelist (configurable, not wildcard)
- Optional API key authentication (`X-API-Key` header)
- Path traversal protection on file uploads
- Pydantic validation on all inputs

## Sample Documents

The `data/sample_documents/` directory includes 8 fusion physics documents covering:

- **Stellarator optimization** — VMEC, DKES, FIELDOPT, quasi-isodynamic design
- **Proxima approach** — QI stellarators, permanent magnets, AI-driven optimization, cost path
- **Plasma confinement** — Tokamak vs. stellarator, W7-X validation
- **MHD stability** — Ballooning modes, magnetic well, beta limits
- **Superconducting coils** — NbTi, Nb3Sn, REBCO, HTS materials
- **Plasma heating** — ECRH, NBI, ICRH, alpha particle confinement
- **Divertor design** — Island divertor, steady-state exhaust
- **Energy transport** — Neoclassical and turbulent transport regimes

## Project Structure

```
engineering-knowledge-graph/
├── src/
│   ├── config.py                  # Central configuration
│   ├── ingestion/
│   │   ├── pdf_loader.py          # PDF/text document loading
│   │   └── text_chunker.py        # Semantic text chunking
│   ├── extraction/
│   │   └── entity_extractor.py    # LLM entity/relationship extraction (11 types, confidence scoring)
│   ├── graph/
│   │   ├── graph_builder.py       # Neo4j write operations (MERGE deduplication)
│   │   └── graph_queries.py       # Neo4j read/query operations
│   ├── vector/
│   │   ├── embeddings.py          # Embedding service (Vertex AI + local fallback)
│   │   ├── vector_store.py        # ChromaDB + hybrid search (BM25 + semantic)
│   │   ├── reranker.py            # Cross-encoder re-ranking
│   │   └── text_preprocessor.py   # W7-X notation normalization, PDF artifact fixing
│   ├── pipeline/
│   │   └── query_engine.py        # 6-step RAG pipeline
│   ├── agents/
│   │   ├── langgraph_agent.py     # Stateful ingestion pipeline (LangGraph)
│   │   └── graph_builder_agent.py # Auto graph improvement agent
│   ├── api/
│   │   └── main.py                # FastAPI REST API
│   ├── app/
│   │   └── streamlit_app.py       # Streamlit dashboard
│   ├── slack/
│   │   └── bot.py                 # Slack bot integration
│   └── mcp/
│       └── server.py              # MCP server for Claude Desktop
├── data/
│   └── sample_documents/          # 8 fusion physics documents
├── tests/                         # 14 test files
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

## Cloud Run Deployment

```bash
export GCP_PROJECT_ID=your-project-id
export GCP_REGION=europe-west1
export NEO4J_URI=bolt://your-neo4j-instance:7687
export NEO4J_PASSWORD=your-password

./cloudrun-deploy.sh
```

---

Built as a demonstration of AI-powered knowledge management for fusion engineering teams.
