"""LangGraph-based ingestion pipeline agent.

Replaces the sequential ingestion pipeline with a stateful, resumable graph
that supports conditional routing, checkpointing, and transparent logging.

Graph topology:
    START -> load_docs -> chunk_docs -> [route_extraction]
        -> extract_llm OR extract_local -> build_graph -> store_vectors
        -> [should_run_cleanup] -> cleanup OR summarize -> END
"""

import logging
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State Definition
# ---------------------------------------------------------------------------

class IngestionState(TypedDict):
    """Typed state flowing through the ingestion pipeline graph."""

    # Inputs
    data_dir: str

    # Pipeline outputs (accumulated through the graph)
    documents: list[Any]
    chunks: list[Any]
    extraction_results: list[Any]
    merged_extraction: Any
    graph_stats: dict
    vector_count: int
    agent_summary: dict | None

    # Control flow
    extraction_mode: str  # "vertex_ai" or "local"

    # Error tracking
    errors: list[str]

    # Final summary
    summary: dict


# ---------------------------------------------------------------------------
# Node Functions
# ---------------------------------------------------------------------------

def load_documents_node(state: IngestionState) -> dict:
    """Load documents from the configured data directory."""
    from src.ingestion.pdf_loader import load_documents

    data_dir = state.get("data_dir", settings.data_dir)
    errors = list(state.get("errors", []))

    try:
        documents = load_documents(data_dir)
        logger.info(f"[LangGraph] Loaded {len(documents)} documents from {data_dir}")
    except Exception as e:
        logger.error(f"[LangGraph] Document loading failed: {e}")
        errors.append(f"Document loading failed: {e}")
        documents = []

    return {"documents": documents, "errors": errors}


def chunk_documents_node(state: IngestionState) -> dict:
    """Split documents into overlapping semantic chunks."""
    from src.ingestion.text_chunker import chunk_documents_auto

    documents = state.get("documents", [])
    if not documents:
        return {"chunks": [], "errors": state.get("errors", []) + ["No documents to chunk"]}

    chunks = chunk_documents_auto(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        structured=settings.use_structured_chunking,
    )
    logger.info(f"[LangGraph] Created {len(chunks)} chunks from {len(documents)} documents")
    return {"chunks": chunks}


def extract_entities_llm_node(state: IngestionState) -> dict:
    """Extract entities and relationships using Vertex AI Gemini."""
    from src.extraction.entity_extractor import EntityExtractor, merge_extraction_results

    chunks = state.get("chunks", [])
    if not chunks:
        return {"extraction_results": [], "merged_extraction": None}

    extractor = EntityExtractor()
    results = extractor.extract_batch(chunks)
    merged = merge_extraction_results(results)

    logger.info(
        f"[LangGraph] LLM extraction: {len(merged.entities)} entities, "
        f"{len(merged.relationships)} relationships"
    )
    return {"extraction_results": results, "merged_extraction": merged}


def extract_entities_local_node(state: IngestionState) -> dict:
    """Extract entities using local keyword-based matching."""
    from src.extraction.entity_extractor import EntityExtractor, merge_extraction_results

    chunks = state.get("chunks", [])
    if not chunks:
        return {"extraction_results": [], "merged_extraction": None}

    # Force local mode
    original = settings.use_vertex_ai
    settings.use_vertex_ai = False
    try:
        extractor = EntityExtractor()
        results = extractor.extract_batch(chunks)
        merged = merge_extraction_results(results)
    finally:
        settings.use_vertex_ai = original

    logger.info(
        f"[LangGraph] Local extraction: {len(merged.entities)} entities, "
        f"{len(merged.relationships)} relationships"
    )
    return {"extraction_results": results, "merged_extraction": merged}


def build_graph_node(state: IngestionState, *, graph_builder) -> dict:
    """Build the Neo4j knowledge graph from extraction results."""
    merged = state.get("merged_extraction")
    if not merged or not graph_builder:
        return {"graph_stats": {}}

    try:
        stats = graph_builder.build_from_extraction(merged)
        logger.info(f"[LangGraph] Graph built: {stats}")
    except Exception as e:
        logger.error(f"[LangGraph] Graph build failed: {e}")
        stats = {"error": str(e)}

    return {"graph_stats": stats}


def store_vectors_node(state: IngestionState, *, vector_store) -> dict:
    """Store chunk embeddings in ChromaDB."""
    chunks = state.get("chunks", [])
    if not chunks or not vector_store:
        return {"vector_count": 0}

    try:
        count = vector_store.add_chunks(chunks)
        logger.info(f"[LangGraph] Stored {count} vectors")
    except Exception as e:
        logger.error(f"[LangGraph] Vector storage failed: {e}")
        count = 0

    return {"vector_count": count}


def run_cleanup_agent_node(state: IngestionState, *, graph_builder, graph_queries) -> dict:
    """Run the graph cleanup agent to merge duplicates and suggest relationships."""
    from src.agents.graph_builder_agent import GraphBuilderAgent

    if not graph_builder or not graph_queries:
        return {"agent_summary": None}

    try:
        agent = GraphBuilderAgent(graph_builder, graph_queries)
        summary = agent.run()
        logger.info(f"[LangGraph] Cleanup agent: {summary.get('merges', 0)} merges")
    except Exception as e:
        logger.error(f"[LangGraph] Cleanup agent failed: {e}")
        summary = {"error": str(e)}

    return {"agent_summary": summary}


def compile_summary_node(state: IngestionState) -> dict:
    """Compile the final pipeline summary."""
    merged = state.get("merged_extraction")
    summary = {
        "documents_loaded": len(state.get("documents", [])),
        "chunks_created": len(state.get("chunks", [])),
        "entities_extracted": len(merged.entities) if merged else 0,
        "relationships_extracted": len(merged.relationships) if merged else 0,
        "graph_stats": state.get("graph_stats", {}),
        "vector_count": state.get("vector_count", 0),
        "agent_summary": state.get("agent_summary"),
        "errors": state.get("errors", []),
    }
    logger.info(f"[LangGraph] Pipeline complete: {summary['documents_loaded']} docs, "
                f"{summary['entities_extracted']} entities")
    return {"summary": summary}


# ---------------------------------------------------------------------------
# Conditional Edge Functions
# ---------------------------------------------------------------------------

def route_extraction(state: IngestionState) -> Literal["extract_llm", "extract_local"]:
    """Route to LLM or local extraction based on configuration."""
    if settings.use_vertex_ai:
        return "extract_llm"
    return "extract_local"


def should_run_cleanup(state: IngestionState) -> Literal["cleanup", "summarize"]:
    """Decide whether to run the cleanup agent based on graph state."""
    stats = state.get("graph_stats", {})
    if stats.get("entities_created", 0) > 0:
        return "cleanup"
    return "summarize"


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_ingestion_graph(
    graph_builder=None,
    graph_queries=None,
    vector_store=None,
    enable_checkpointing: bool = True,
):
    """Build and compile the LangGraph ingestion pipeline.

    Args:
        graph_builder: Neo4j GraphBuilder instance.
        graph_queries: Neo4j GraphQueryEngine instance.
        vector_store: ChromaDB VectorStore instance.
        enable_checkpointing: Whether to enable in-memory checkpointing.

    Returns:
        Compiled StateGraph ready for invocation.
    """
    workflow = StateGraph(IngestionState)

    # Add nodes
    workflow.add_node("load_docs", load_documents_node)
    workflow.add_node("chunk_docs", chunk_documents_node)
    workflow.add_node("extract_llm", extract_entities_llm_node)
    workflow.add_node("extract_local", extract_entities_local_node)
    workflow.add_node(
        "build_graph",
        lambda state: build_graph_node(state, graph_builder=graph_builder),
    )
    workflow.add_node(
        "store_vectors",
        lambda state: store_vectors_node(state, vector_store=vector_store),
    )
    workflow.add_node(
        "cleanup",
        lambda state: run_cleanup_agent_node(
            state, graph_builder=graph_builder, graph_queries=graph_queries,
        ),
    )
    workflow.add_node("summarize", compile_summary_node)

    # Define edges
    workflow.add_edge(START, "load_docs")
    workflow.add_edge("load_docs", "chunk_docs")
    workflow.add_conditional_edges("chunk_docs", route_extraction)
    workflow.add_edge("extract_llm", "build_graph")
    workflow.add_edge("extract_local", "build_graph")
    workflow.add_edge("build_graph", "store_vectors")
    workflow.add_conditional_edges("store_vectors", should_run_cleanup)
    workflow.add_edge("cleanup", "summarize")
    workflow.add_edge("summarize", END)

    # Compile with optional checkpointing
    checkpointer = MemorySaver() if enable_checkpointing else None
    return workflow.compile(checkpointer=checkpointer)
