"""RAG query engine combining vector search, graph queries, and LLM reasoning."""

import json
import logging
from typing import Optional

from pydantic import BaseModel

from src.config import settings
from src.graph.graph_queries import GraphQueryEngine
from src.vector.reranker import Reranker
from src.vector.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


class QueryResponse(BaseModel):
    """Structured response from the query engine."""

    answer: str
    sources: list[dict] = []
    graph_context: list[dict] = []


REASONING_PROMPT = """You are an expert assistant for fusion energy research, with deep knowledge
of stellarator physics, magnetic confinement, and plasma optimization.
Answer the user's question using ONLY the context provided below.
If the context is insufficient, say so clearly.

When discussing stellarator optimization, be precise about:
- The distinction between quasi-isodynamic (QI), quasi-axisymmetric (QA), and quasi-helical (QH) approaches
- Computational tools (VMEC, DKES, STELLOPT, FIELDOPT) and what each computes
- Material properties of superconductors (REBCO, NbTi, Nb3Sn) and permanent magnets
- Design metrics (effective ripple, bootstrap current fraction, alpha particle losses)

## Retrieved Document Chunks
{chunks_context}

## Knowledge Graph Context
{graph_context}

## Question
{question}

Provide a clear, technically precise answer. Reference specific entities, relationships,
and sources where relevant. Use proper physics terminology."""

ENTITY_EXTRACTION_PROMPT = """Extract the key scientific/technical entities from this question.
Return ONLY a JSON list of entity name strings, no explanation.

Question: {question}

Example output: ["plasma confinement", "stellarator", "magnetic field"]

Entities:"""

QUERY_EXPANSION_PROMPT = """Given this technical question about fusion physics,
generate 2-3 alternative phrasings or related terms that would help find relevant documents.
Return ONLY a JSON list of strings, no explanation.

Question: {question}

Alternative phrasings:"""

# Domain-specific synonym map for local query expansion
FUSION_SYNONYMS = {
    # Device names
    "stellarator": ["helical device", "helias", "heliotron"],
    "tokamak": ["toroidal device"],
    "w7-x": ["wendelstein 7-x", "wendelstein"],
    "wendelstein 7-x": ["w7-x", "wendelstein"],
    "iter": ["international thermonuclear experimental reactor"],
    # Physics concepts
    "plasma confinement": ["confinement time", "energy confinement"],
    "mhd": ["magnetohydrodynamic", "mhd stability"],
    "neoclassical": ["neoclassical transport", "classical transport"],
    "bootstrap current": ["self-generated current", "pressure-driven current"],
    "divertor": ["island divertor", "detached divertor"],
    "beta": ["plasma beta", "normalized beta"],
    # Optimization approaches (Proxima-relevant)
    "quasi-isodynamic": ["qi", "qi optimization", "quasi-isodynamicity"],
    "qi": ["quasi-isodynamic", "quasi-isodynamicity"],
    "quasi-axisymmetric": ["qa", "quasi-axisymmetry"],
    "quasi-symmetric": ["quasi-symmetry", "qs"],
    # Computational tools
    "vmec": ["variational moments equilibrium code"],
    "stellopt": ["stellarator optimization code"],
    "fieldopt": ["field optimization"],
    "dkes": ["drift kinetic equation solver"],
    # Materials (Proxima-relevant)
    "rebco": ["rare earth barium copper oxide", "hts tape"],
    "hts": ["high-temperature superconductor", "high temperature superconductor", "rebco"],
    "nbti": ["niobium-titanium", "niobium titanium"],
    "nb3sn": ["niobium-tin", "niobium tin"],
    "permanent magnet": ["permanent magnets", "pm stellarator"],
    # Design metrics
    "effective ripple": ["epsilon effective", "neoclassical ripple"],
    "rotational transform": ["iota", "transform profile"],
    "aspect ratio": ["major radius to minor radius ratio"],
}


class QueryEngine:
    """Orchestrates vector search + graph retrieval + LLM reasoning."""

    def __init__(
        self,
        vector_store: VectorStore,
        graph_query_engine: GraphQueryEngine | None = None,
    ):
        self._vector_store = vector_store
        self._graph = graph_query_engine
        self._llm = None
        self._reranker = None

        if settings.use_vertex_ai:
            self._init_vertex_llm()

        if settings.enable_reranking:
            try:
                self._reranker = Reranker()
            except Exception as e:
                logger.warning(f"Reranker initialization failed: {e}")

    def _init_vertex_llm(self):
        """Initialize Vertex AI Gemini for reasoning."""
        try:
            import vertexai
            from vertexai.generative_models import GenerativeModel

            vertexai.init(
                project=settings.gcp_project_id,
                location=settings.gcp_region,
            )
            self._llm = GenerativeModel(settings.vertex_llm_model)
            logger.info(f"Query engine LLM initialized: {settings.vertex_llm_model}")
        except Exception as e:
            logger.warning(f"Failed to init Vertex AI for query engine: {e}")

    def query(self, question: str, top_k: int = 5) -> QueryResponse:
        """Answer a question using vector search, graph context, and LLM reasoning.

        Pipeline:
        1. Query expansion (optional)
        2. Hybrid or semantic retrieval
        3. Cross-encoder re-ranking (optional)
        4. Score thresholding
        5. Graph context retrieval
        6. LLM synthesis

        Args:
            question: The user's question.
            top_k: Number of final results to use.

        Returns:
            QueryResponse with answer, sources, and graph context.
        """
        # Step 1: Query expansion
        if settings.enable_query_expansion:
            queries = self._expand_query(question)
        else:
            queries = [question]

        # Step 2: Retrieve for each query variant, deduplicate
        fetch_k = settings.retrieval_top_k if self._reranker and self._reranker.is_available else top_k
        all_results: list[SearchResult] = []
        seen_ids: set[str] = set()

        for q in queries:
            if settings.enable_hybrid_search:
                results = self._vector_store.hybrid_search(q, top_k=fetch_k)
            else:
                results = self._vector_store.search(q, top_k=fetch_k)

            for r in results:
                key = r.chunk_id or r.chunk_text[:50]
                if key not in seen_ids:
                    seen_ids.add(key)
                    all_results.append(r)

        # Step 3: Re-rank against the original question
        if self._reranker and self._reranker.is_available:
            all_results = self._reranker.rerank(question, all_results, top_k=top_k)

        # Step 4: Score thresholding
        all_results = self._filter_by_score(all_results)

        sources = [r.to_dict() for r in all_results]

        # Step 5: Graph context
        graph_context = self._get_graph_context(question) if self._graph else []

        # Step 6: Build context and reason
        chunks_text = "\n\n".join(
            f"[Source: {r.metadata.get('filename', 'unknown')}] {r.chunk_text}"
            for r in all_results
        ) or "No relevant document chunks found."

        graph_text = self._format_graph_context(graph_context)

        answer = self._reason(question, chunks_text, graph_text)

        return QueryResponse(
            answer=answer,
            sources=sources,
            graph_context=graph_context,
        )

    # ------------------------------------------------------------------
    # Score thresholding
    # ------------------------------------------------------------------

    def _filter_by_score(self, results: list[SearchResult]) -> list[SearchResult]:
        """Remove results below the relevance threshold."""
        if self._reranker and self._reranker.is_available:
            threshold = settings.min_relevance_score
        else:
            threshold = settings.min_vector_score

        filtered = [r for r in results if r.score >= threshold]

        if len(filtered) < len(results):
            logger.info(
                f"Score thresholding: {len(results)} -> {len(filtered)} results "
                f"(threshold={threshold})"
            )

        # Always return at least 1 result if any exist
        if not filtered and results:
            return [results[0]]

        return filtered

    # ------------------------------------------------------------------
    # Query expansion
    # ------------------------------------------------------------------

    def _expand_query(self, question: str) -> list[str]:
        """Generate query expansions for better recall.

        Returns the original question plus up to 3 alternative phrasings.
        """
        expansions = [question]

        if settings.use_vertex_ai and self._llm:
            try:
                prompt = QUERY_EXPANSION_PROMPT.format(question=question)
                response = self._llm.generate_content(
                    prompt,
                    generation_config={"temperature": 0.3, "max_output_tokens": 256},
                )
                raw = response.text.strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[1]
                    if raw.endswith("```"):
                        raw = raw[:-3]
                alternatives = json.loads(raw)
                if isinstance(alternatives, list):
                    expansions.extend(str(a) for a in alternatives[:3])
            except Exception as e:
                logger.warning(f"LLM query expansion failed: {e}")
                expansions.extend(self._expand_query_local(question))
        else:
            expansions.extend(self._expand_query_local(question))

        return expansions

    def _expand_query_local(self, question: str) -> list[str]:
        """Local synonym-based query expansion."""
        q_lower = question.lower()
        expansions = []

        for term, synonyms in FUSION_SYNONYMS.items():
            if term in q_lower:
                for syn in synonyms[:2]:
                    expanded = q_lower.replace(term, syn)
                    if expanded != q_lower:
                        expansions.append(expanded)

        return expansions[:3]

    # ------------------------------------------------------------------
    # Graph context
    # ------------------------------------------------------------------

    def _get_graph_context(self, question: str) -> list[dict]:
        """Extract entities from question and fetch their graph neighborhoods."""
        entity_names = self._extract_question_entities(question)
        context = []
        depth = settings.graph_traversal_depth
        max_neighbors = settings.graph_max_neighbors

        for name in entity_names:
            # Use fulltext search (falls back to CONTAINS if unavailable)
            matches = self._graph.search_nodes_fulltext(name, top_k=3)
            for match in matches[:3]:
                if depth > 1:
                    subgraph = self._graph.get_subgraph(
                        match["name"], depth=depth
                    )
                    neighbors = []
                    for edge in subgraph.get("edges", [])[:max_neighbors]:
                        neighbors.append(
                            {
                                "name": (
                                    edge["target"]
                                    if edge.get("source") == match["name"]
                                    else edge.get("source", "?")
                                ),
                                "relation": edge.get("relation", "related_to"),
                                "direction": (
                                    "outgoing"
                                    if edge.get("source") == match["name"]
                                    else "incoming"
                                ),
                            }
                        )
                else:
                    neighbors = self._graph.get_neighbors(match["name"])[
                        :max_neighbors
                    ]

                context.append(
                    {
                        "name": match["name"],
                        "type": match.get("type", "unknown"),
                        "score": match.get("score", 0.0),
                        "neighbors": neighbors,
                    }
                )

        return context

    def _format_graph_context(self, graph_context: list[dict]) -> str:
        """Format graph context for the LLM prompt, prioritized by relevance."""
        if not graph_context:
            return "No graph context available."

        # Deduplicate by entity name
        seen: set[str] = set()
        unique = []
        for item in graph_context:
            if item["name"] not in seen:
                seen.add(item["name"])
                unique.append(item)

        # Sort by fulltext score (higher = more relevant)
        unique.sort(key=lambda x: x.get("score", 0.0), reverse=True)

        lines = []
        for item in unique[:10]:
            neighbor_text = ", ".join(
                f"{n.get('relation', '?')} -> {n.get('name', '?')}"
                for n in item.get("neighbors", [])[:5]
            )
            lines.append(
                f"- {item['name']} ({item.get('type', 'unknown')}): {neighbor_text}"
            )

        return "\n".join(lines) or "No graph context available."

    # ------------------------------------------------------------------
    # Entity extraction
    # ------------------------------------------------------------------

    def _extract_question_entities(self, question: str) -> list[str]:
        """Extract key entities from a question using LLM or keyword matching."""
        if settings.use_vertex_ai and self._llm:
            return self._extract_entities_with_llm(question)
        return self._extract_entities_keyword(question)

    def _extract_entities_with_llm(self, question: str) -> list[str]:
        """Use LLM to extract entity names from a question."""
        try:
            prompt = ENTITY_EXTRACTION_PROMPT.format(question=question)
            response = self._llm.generate_content(
                prompt,
                generation_config={"temperature": 0.0, "max_output_tokens": 256},
            )
            raw = response.text.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1]
                if raw.endswith("```"):
                    raw = raw[:-3]
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"LLM entity extraction failed: {e}")
            return self._extract_entities_keyword(question)

    def _extract_entities_keyword(self, question: str) -> list[str]:
        """Simple keyword-based entity extraction fallback."""
        question_lower = question.lower()

        # Known domain terms to look for
        domain_terms = [
            "plasma confinement", "magnetic confinement", "stellarator", "tokamak",
            "wendelstein 7-x", "w7-x", "iter", "magnetic field", "plasma stability",
            "fusion energy", "energy transport", "plasma equilibrium",
            "neoclassical transport", "turbulence", "bootstrap current",
            "magnetic field optimization", "plasma beta", "rotational transform",
            "aspect ratio", "plasma density", "confinement time",
            "grad-shafranov equation", "mhd stability", "helias",
            # Proxima-relevant terms
            "quasi-isodynamic", "quasi-axisymmetric", "quasi-symmetry",
            "permanent magnet", "vmec", "stellopt", "fieldopt", "dkes",
            "rebco", "hts", "nbti", "nb3sn",
            "effective ripple", "bootstrap current minimization",
            "neoclassical optimization", "turbulent transport",
            "coil complexity", "alpha particle confinement",
        ]

        found = [term for term in domain_terms if term in question_lower]

        # Also extract significant words (>4 chars, not stopwords)
        stopwords = {
            "what", "which", "where", "when", "does", "that", "this",
            "with", "from", "about", "have", "been", "their", "there",
            "these", "those", "between", "could", "would", "should",
            "relate", "influence", "discuss", "experiments", "parameters",
        }
        words = question_lower.split()
        for word in words:
            clean = word.strip("?.,!")
            if len(clean) > 4 and clean not in stopwords and clean not in found:
                found.append(clean)

        return found[:10]  # Limit to avoid excessive queries

    # ------------------------------------------------------------------
    # Reasoning
    # ------------------------------------------------------------------

    def _reason(self, question: str, chunks_context: str, graph_context: str) -> str:
        """Use LLM to synthesize an answer from context."""
        if settings.use_vertex_ai and self._llm:
            return self._reason_with_llm(question, chunks_context, graph_context)
        return self._reason_local(question, chunks_context, graph_context)

    def _reason_with_llm(
        self, question: str, chunks_context: str, graph_context: str
    ) -> str:
        """Generate answer using Vertex AI Gemini."""
        try:
            prompt = REASONING_PROMPT.format(
                chunks_context=chunks_context,
                graph_context=graph_context,
                question=question,
            )
            response = self._llm.generate_content(
                prompt,
                generation_config={"temperature": 0.3, "max_output_tokens": 1024},
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"LLM reasoning failed: {e}")
            return self._reason_local(question, chunks_context, graph_context)

    def _reason_local(
        self, question: str, chunks_context: str, graph_context: str
    ) -> str:
        """Construct a simple answer from context without LLM."""
        parts = [
            f"**Question:** {question}\n",
            "**Relevant document excerpts:**",
            chunks_context[:2000],
            "\n**Related knowledge graph entities:**",
            graph_context[:1000],
            "\n---",
            "_Note: This answer was generated in local mode without LLM reasoning. "
            "Enable Vertex AI (USE_VERTEX_AI=true) for synthesized answers._",
        ]
        return "\n\n".join(parts)
