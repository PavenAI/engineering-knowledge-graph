"""FastAPI REST API for the Engineering Knowledge Graph platform."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.agents.graph_builder_agent import GraphBuilderAgent
from src.agents.langgraph_agent import build_ingestion_graph
from src.config import settings
from src.extraction.entity_extractor import EntityExtractor, merge_extraction_results
from src.graph.graph_builder import GraphBuilder
from src.graph.graph_queries import GraphQueryEngine
from src.ingestion.coordinator import IngestionCoordinator
from src.ingestion.pdf_loader import load_documents
from src.ingestion.text_chunker import chunk_documents
from src.pipeline.query_engine import QueryEngine
from src.state.ingestion_tracker import IngestionTracker
from src.vector.embeddings import EmbeddingService
from src.vector.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Global service instances
graph_builder: GraphBuilder | None = None
graph_queries: GraphQueryEngine | None = None
vector_store: VectorStore | None = None
query_engine: QueryEngine | None = None
entity_extractor: EntityExtractor | None = None
embedding_service: EmbeddingService | None = None
ingestion_tracker: IngestionTracker | None = None
ingestion_coordinator: IngestionCoordinator | None = None
ingestion_graph = None  # LangGraph compiled pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage service lifecycle: connect on startup, close on shutdown."""
    global graph_builder, graph_queries, vector_store, query_engine
    global entity_extractor, embedding_service
    global ingestion_tracker, ingestion_coordinator, ingestion_graph

    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Living Engineering Handbook API...")

    # Initialize services
    try:
        graph_builder = GraphBuilder()
        graph_builder.connect()
    except Exception as e:
        logger.warning(f"Neo4j connection failed: {e}. Graph features will be unavailable.")
        graph_builder = None

    try:
        graph_queries = GraphQueryEngine()
        graph_queries.connect()
    except Exception as e:
        logger.warning(f"Graph query engine init failed: {e}")
        graph_queries = None

    # Initialize ingestion state tracker (uses same Neo4j)
    try:
        ingestion_tracker = IngestionTracker()
        ingestion_tracker.connect()
    except Exception as e:
        logger.warning(f"Ingestion tracker init failed: {e}")
        ingestion_tracker = None

    try:
        embedding_service = EmbeddingService()
        vector_store = VectorStore(embedding_service)
    except Exception as e:
        logger.warning(f"Vector store init failed: {e}")
        vector_store = None

    if vector_store:
        query_engine = QueryEngine(vector_store, graph_queries)

    entity_extractor = EntityExtractor()

    # Initialize the ingestion coordinator
    if ingestion_tracker:
        ingestion_coordinator = IngestionCoordinator(
            tracker=ingestion_tracker,
            entity_extractor=entity_extractor,
            graph_builder=graph_builder,
            vector_store=vector_store,
        )

    # Initialize LangGraph ingestion pipeline
    if settings.enable_langgraph:
        try:
            ingestion_graph = build_ingestion_graph(
                graph_builder=graph_builder,
                graph_queries=graph_queries,
                vector_store=vector_store,
                enable_checkpointing=settings.langgraph_checkpointing,
            )
            logger.info("LangGraph ingestion pipeline initialized")
        except Exception as e:
            logger.warning(f"LangGraph init failed: {e}. Using sequential fallback.")
            ingestion_graph = None

    logger.info("API services initialized")
    yield

    # Shutdown
    if graph_builder:
        graph_builder.close()
    if graph_queries:
        graph_queries.close()
    if ingestion_tracker:
        ingestion_tracker.close()
    logger.info("API services shut down")


app = FastAPI(
    title="Engineering Knowledge Graph API",
    description=(
        "AI-powered knowledge graph platform for technical documents. "
        "Ingests documents, extracts entities and relationships, "
        "builds a knowledge graph, and enables semantic search."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.cors_allowed_origins.split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def verify_api_key(x_api_key: str | None = Header(default=None)):
    """Optional API key verification. Disabled when api_key is not configured."""
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


# --- Response Models ---


class HealthResponse(BaseModel):
    status: str
    services: dict


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_created: int
    entities_extracted: int
    relationships_extracted: int
    graph_stats: dict
    agent_summary: dict | None = None


class QueryResponseModel(BaseModel):
    answer: str
    sources: list[dict]
    graph_context: list[dict]


class GraphResponse(BaseModel):
    nodes: list[dict]
    edges: list[dict]
    stats: dict


class IngestionActivityResponse(BaseModel):
    recent: list[dict]
    total_documents: int


# --- Endpoints ---


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint reporting status of all services."""
    services = {
        "neo4j": graph_builder is not None,
        "vector_store": vector_store is not None,
        "query_engine": query_engine is not None,
        "vertex_ai": settings.use_vertex_ai,
        "ingestion_tracker": ingestion_tracker is not None,
        "google_drive_enabled": settings.google_drive_enabled,
        "slack_enabled": settings.slack_enabled,
    }

    # Test Neo4j connection
    if graph_builder:
        try:
            stats = graph_builder.get_stats()
            services["neo4j_stats"] = stats
        except Exception:
            services["neo4j"] = False

    # Vector store stats
    if vector_store:
        services["vector_store_count"] = vector_store.count()

    status = "healthy" if any(services.values()) else "degraded"
    return HealthResponse(status=status, services=services)


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(verify_api_key)])
async def ingest_documents(
    data_dir: str = Query(
        default=None,
        description="Directory containing documents to ingest. Defaults to configured data_dir.",
    ),
    files: list[UploadFile] | None = File(default=None, description="Upload files directly"),
):
    """Ingest documents: load, chunk, extract entities, build graph, store vectors."""
    if not entity_extractor:
        raise HTTPException(status_code=503, detail="Entity extractor not initialized")

    target_dir = data_dir or settings.data_dir

    # Handle file uploads
    if files:
        import tempfile

        target_dir = tempfile.mkdtemp(prefix="ingest_")
        for upload_file in files:
            # Path traversal protection: strip directory components
            safe_filename = os.path.basename(upload_file.filename)
            if not safe_filename or safe_filename.startswith("."):
                raise HTTPException(status_code=400, detail=f"Invalid filename: {upload_file.filename}")
            file_path = os.path.join(target_dir, safe_filename)
            content = await upload_file.read()
            with open(file_path, "wb") as f:
                f.write(content)

    # --- LangGraph pipeline (if enabled) ---
    if ingestion_graph and settings.enable_langgraph:
        import uuid

        initial_state = {
            "data_dir": target_dir,
            "documents": [],
            "chunks": [],
            "extraction_results": [],
            "merged_extraction": None,
            "graph_stats": {},
            "vector_count": 0,
            "agent_summary": None,
            "extraction_mode": "vertex_ai" if settings.use_vertex_ai else "local",
            "errors": [],
            "summary": {},
        }
        config = {"configurable": {"thread_id": f"ingest_{uuid.uuid4().hex[:8]}"}}

        try:
            final_state = ingestion_graph.invoke(initial_state, config)
            summary = final_state.get("summary", {})
            return IngestResponse(
                documents_loaded=summary.get("documents_loaded", 0),
                chunks_created=summary.get("chunks_created", 0),
                entities_extracted=summary.get("entities_extracted", 0),
                relationships_extracted=summary.get("relationships_extracted", 0),
                graph_stats=summary.get("graph_stats", {}),
                agent_summary=summary.get("agent_summary"),
            )
        except Exception as e:
            logger.error(f"LangGraph pipeline failed: {e}. Falling back to sequential.")

    # --- Sequential fallback ---
    # Step 1: Load documents
    documents = load_documents(target_dir)
    if not documents:
        raise HTTPException(status_code=400, detail=f"No documents found in {target_dir}")

    # Step 2: Chunk documents
    chunks = chunk_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    # Step 3: Extract entities and relationships
    results = entity_extractor.extract_batch(chunks)
    merged = merge_extraction_results(results)

    # Step 4: Build graph
    graph_stats = {}
    if graph_builder:
        try:
            graph_stats = graph_builder.build_from_extraction(merged)
        except Exception as e:
            logger.error(f"Graph build failed: {e}")
            graph_stats = {"error": str(e)}

    # Step 5: Store vectors
    if vector_store:
        try:
            vector_store.add_chunks(chunks)
        except Exception as e:
            logger.error(f"Vector store failed: {e}")

    # Step 6: Run Graph Builder Agent
    agent_summary = None
    if graph_builder and graph_queries:
        try:
            agent = GraphBuilderAgent(graph_builder, graph_queries)
            agent_summary = agent.run()
        except Exception as e:
            logger.error(f"Graph builder agent failed: {e}")

    return IngestResponse(
        documents_loaded=len(documents),
        chunks_created=len(chunks),
        entities_extracted=len(merged.entities),
        relationships_extracted=len(merged.relationships),
        graph_stats=graph_stats,
        agent_summary=agent_summary,
    )


@app.get("/query", response_model=QueryResponseModel)
async def query_knowledge(
    q: str = Query(..., description="Question to ask about the knowledge graph"),
    top_k: int = Query(default=5, description="Number of vector search results"),
):
    """Ask a question — combines vector search, graph context, and LLM reasoning."""
    if not query_engine:
        raise HTTPException(
            status_code=503,
            detail="Query engine not available. Ensure Neo4j and vector store are running.",
        )

    try:
        response = query_engine.query(q, top_k=top_k)
        return QueryResponseModel(
            answer=response.answer,
            sources=response.sources,
            graph_context=response.graph_context,
        )
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph", response_model=GraphResponse)
async def get_graph():
    """Return the full knowledge graph (nodes and edges)."""
    if not graph_queries:
        raise HTTPException(status_code=503, detail="Neo4j not connected")

    try:
        nodes = graph_queries.get_all_nodes()
        edges = graph_queries.get_all_edges()
        stats = graph_builder.get_stats() if graph_builder else {}
        return GraphResponse(nodes=nodes, edges=edges, stats=stats)
    except Exception as e:
        logger.error(f"Graph retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/search")
async def search_graph(
    q: str = Query(..., description="Search term for entity names"),
):
    """Search for entities in the knowledge graph by name."""
    if not graph_queries:
        raise HTTPException(status_code=503, detail="Neo4j not connected")

    try:
        results = graph_queries.search_nodes(q)
        enriched = []
        for node in results:
            neighbors = graph_queries.get_neighbors(node["name"])
            enriched.append({**node, "neighbors": neighbors})
        return {"results": enriched}
    except Exception as e:
        logger.error(f"Graph search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/ingestion/status", response_model=IngestionActivityResponse)
async def ingestion_status(
    limit: int = Query(default=20, description="Number of recent records to return"),
):
    """Show recent ingestion activity — documents ingested, their sources, and status."""
    if not ingestion_tracker:
        raise HTTPException(
            status_code=503,
            detail="Ingestion tracker not available. Ensure Neo4j is running.",
        )

    try:
        recent = ingestion_tracker.get_recent_activity(limit=limit)
        return IngestionActivityResponse(
            recent=[
                {
                    "source_id": r.source_id,
                    "source_type": r.source_type,
                    "filename": r.filename,
                    "status": r.status.value,
                    "entity_count": r.entity_count,
                    "relationship_count": r.relationship_count,
                    "ingested_at": str(r.ingested_at) if r.ingested_at else None,
                    "updated_at": str(r.updated_at) if r.updated_at else None,
                    "error_message": r.error_message,
                }
                for r in recent
            ],
            total_documents=len(recent),
        )
    except Exception as e:
        logger.error(f"Ingestion status failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# --- Static frontend ---

STATIC_DIR = Path(__file__).parent.parent / "static"


@app.get("/")
async def serve_frontend():
    """Serve the main webapp."""
    return FileResponse(STATIC_DIR / "index.html")
