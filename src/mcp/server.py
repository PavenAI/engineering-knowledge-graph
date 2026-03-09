"""MCP Server exposing the Engineering Knowledge Graph to LLM clients.

Provides tools for querying, searching, and ingesting into the knowledge graph
via the Model Context Protocol (MCP). Compatible with Claude Desktop and any
MCP-compliant client.

Run with:
    python -m src.mcp

Register in Claude Desktop config (~/.claude/claude_desktop_config.json):
    {
      "mcpServers": {
        "engineering-knowledge-graph": {
          "command": "python",
          "args": ["-m", "src.mcp"],
          "cwd": "/path/to/engineering-knowledge-graph"
        }
      }
    }
"""

import json
import logging

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Resource, TextContent, Tool

from src.config import settings
from src.extraction.entity_extractor import EntityExtractor, merge_extraction_results
from src.graph.graph_builder import GraphBuilder
from src.graph.graph_queries import GraphQueryEngine
from src.ingestion.pdf_loader import Document
from src.ingestion.text_chunker import chunk_document, chunk_document_structured
from src.pipeline.query_engine import QueryEngine
from src.vector.embeddings import EmbeddingService
from src.vector.vector_store import VectorStore

logger = logging.getLogger(__name__)

# MCP Server instance
server = Server("engineering-knowledge-graph")

# Backend service instances (initialized on startup)
_graph_builder: GraphBuilder | None = None
_graph_queries: GraphQueryEngine | None = None
_vector_store: VectorStore | None = None
_query_engine: QueryEngine | None = None
_entity_extractor: EntityExtractor | None = None


def _init_services():
    """Initialize all backend services (same pattern as api/main.py lifespan)."""
    global _graph_builder, _graph_queries, _vector_store, _query_engine, _entity_extractor

    try:
        _graph_builder = GraphBuilder()
        _graph_builder.connect()
    except Exception as e:
        logger.warning(f"Neo4j connection failed: {e}")
        _graph_builder = None

    try:
        _graph_queries = GraphQueryEngine()
        _graph_queries.connect()
    except Exception as e:
        logger.warning(f"Graph query engine init failed: {e}")
        _graph_queries = None

    try:
        embedding_service = EmbeddingService()
        _vector_store = VectorStore(embedding_service)
    except Exception as e:
        logger.warning(f"Vector store init failed: {e}")
        _vector_store = None

    if _vector_store:
        _query_engine = QueryEngine(_vector_store, _graph_queries)

    _entity_extractor = EntityExtractor()

    logger.info("MCP server backend services initialized")


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@server.list_tools()
async def list_tools() -> list[Tool]:
    """Expose knowledge graph capabilities as MCP tools."""
    return [
        Tool(
            name="query_knowledge_graph",
            description=(
                "Ask a question about the fusion physics knowledge graph. "
                "Uses RAG: vector search + graph context + LLM reasoning. "
                "Best for questions about stellarators, plasma confinement, W7-X, etc."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The question to answer about fusion physics",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of vector search results (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["question"],
            },
        ),
        Tool(
            name="search_entities",
            description="Search for entities in the knowledge graph by name.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search term to match against entity names",
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_entity_neighbors",
            description=(
                "Get all entities directly connected to a given entity "
                "in the knowledge graph, with relationship types."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "entity_name": {
                        "type": "string",
                        "description": "Exact name of the entity to find neighbors for",
                    },
                },
                "required": ["entity_name"],
            },
        ),
        Tool(
            name="ingest_document",
            description=(
                "Ingest a text document into the knowledge graph. "
                "Extracts entities and relationships, builds graph, stores vectors."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Document text content to ingest",
                    },
                    "filename": {
                        "type": "string",
                        "description": "Document filename for metadata",
                        "default": "mcp_document.txt",
                    },
                },
                "required": ["text"],
            },
        ),
        Tool(
            name="get_graph_stats",
            description="Get statistics about the knowledge graph: node count, edge count.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Execute a tool and return results."""

    if name == "query_knowledge_graph":
        if not _query_engine:
            return [TextContent(type="text", text="Query engine not available. Ensure Neo4j and vector store are running.")]
        response = _query_engine.query(
            arguments["question"],
            top_k=arguments.get("top_k", 5),
        )
        return [TextContent(type="text", text=json.dumps({
            "answer": response.answer,
            "sources": response.sources,
            "graph_context": response.graph_context,
        }, indent=2, default=str))]

    elif name == "search_entities":
        if not _graph_queries:
            return [TextContent(type="text", text="Graph database not available.")]
        results = _graph_queries.search_nodes(arguments["query"])
        enriched = []
        for node in results:
            neighbors = _graph_queries.get_neighbors(node["name"])
            enriched.append({**node, "neighbors": neighbors})
        return [TextContent(type="text", text=json.dumps(enriched, indent=2, default=str))]

    elif name == "get_entity_neighbors":
        if not _graph_queries:
            return [TextContent(type="text", text="Graph database not available.")]
        neighbors = _graph_queries.get_neighbors(arguments["entity_name"])
        return [TextContent(type="text", text=json.dumps(neighbors, indent=2, default=str))]

    elif name == "ingest_document":
        text = arguments["text"]
        filename = arguments.get("filename", "mcp_document.txt")
        doc = Document(
            content=text,
            metadata={"filename": filename, "source": "mcp", "type": "text"},
        )
        chunk_fn = chunk_document_structured if settings.use_structured_chunking else chunk_document
        chunks = chunk_fn(
            doc,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        entities_count = 0
        rels_count = 0
        if _entity_extractor:
            results = _entity_extractor.extract_batch(chunks)
            merged = merge_extraction_results(results)
            entities_count = len(merged.entities)
            rels_count = len(merged.relationships)
            if _graph_builder:
                _graph_builder.build_from_extraction(merged)

        if _vector_store:
            _vector_store.add_chunks(chunks)

        return [TextContent(type="text", text=json.dumps({
            "status": "ingested",
            "chunks_created": len(chunks),
            "entities_extracted": entities_count,
            "relationships_extracted": rels_count,
        }, indent=2))]

    elif name == "get_graph_stats":
        if not _graph_builder:
            return [TextContent(type="text", text="Graph database not available.")]
        stats = _graph_builder.get_stats()
        return [TextContent(type="text", text=json.dumps(stats, indent=2, default=str))]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------

@server.list_resources()
async def list_resources() -> list[Resource]:
    """Expose knowledge graph data as browsable MCP resources."""
    return [
        Resource(
            uri="kg://entities",
            name="All Entities",
            description="List of all entities in the knowledge graph",
        ),
        Resource(
            uri="kg://stats",
            name="Graph Statistics",
            description="Node and edge counts for the knowledge graph",
        ),
        Resource(
            uri="kg://entity-types",
            name="Entity Types",
            description="Available entity type categories (concept, device, parameter, etc.)",
        ),
    ]


@server.read_resource()
async def read_resource(uri: str) -> str:
    """Read a knowledge graph resource by URI."""
    if uri == "kg://entities":
        if not _graph_queries:
            return json.dumps({"error": "Graph database not available"})
        nodes = _graph_queries.get_all_nodes()
        return json.dumps(nodes, indent=2, default=str)

    elif uri == "kg://stats":
        if not _graph_builder:
            return json.dumps({"error": "Graph database not available"})
        return json.dumps(_graph_builder.get_stats(), indent=2, default=str)

    elif uri == "kg://entity-types":
        if not _graph_queries:
            return json.dumps({"error": "Graph database not available"})
        types = _graph_queries.get_entity_types()
        return json.dumps(types, indent=2, default=str)

    return json.dumps({"error": f"Unknown resource: {uri}"})


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

async def main():
    """Start the MCP server with stdio transport."""
    logging.basicConfig(level=logging.INFO)
    _init_services()

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
