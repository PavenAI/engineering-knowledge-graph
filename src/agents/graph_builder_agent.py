"""Graph Builder Agent — reviews and improves the knowledge graph automatically.

Runs after document ingestion to:
1. Find and merge duplicate/similar entities
2. Suggest missing relationships
3. Log all actions for transparency
"""

import logging

from src.config import settings
from src.graph.graph_builder import GraphBuilder
from src.graph.graph_queries import GraphQueryEngine

logger = logging.getLogger(__name__)


class GraphBuilderAgent:
    """Automated agent that reviews and improves the knowledge graph."""

    def __init__(
        self,
        graph_builder: GraphBuilder,
        graph_queries: GraphQueryEngine,
    ):
        self._builder = graph_builder
        self._queries = graph_queries
        self._llm = None
        self._actions_log: list[str] = []

        if settings.use_vertex_ai:
            self._init_llm()

    def _init_llm(self):
        """Initialize LLM for intelligent merging decisions."""
        try:
            import vertexai
            from vertexai.generative_models import GenerativeModel

            vertexai.init(
                project=settings.gcp_project_id,
                location=settings.gcp_region,
            )
            self._llm = GenerativeModel(settings.vertex_llm_model)
        except Exception as e:
            logger.warning(f"Agent LLM init failed: {e}")

    def run(self) -> dict:
        """Execute the full agent pipeline.

        Returns:
            Summary of actions taken.
        """
        logger.info("Graph Builder Agent started")
        self._actions_log = []

        # Step 1: Find and merge duplicate entities
        merge_count = self._merge_duplicates()

        # Step 2: Suggest and add missing relationships
        new_rels = self._suggest_relationships()

        summary = {
            "merges": merge_count,
            "new_relationships": new_rels,
            "actions": self._actions_log,
        }

        logger.info(
            f"Graph Builder Agent finished: "
            f"{merge_count} merges, {new_rels} new relationships"
        )
        return summary

    def _merge_duplicates(self) -> int:
        """Find and merge duplicate or near-duplicate entity nodes.

        Strategy:
        - Group entities by normalized name similarity
        - Merge nodes that are clearly the same (e.g., "W7-X" and "Wendelstein 7-X")
        """
        nodes = self._queries.get_all_nodes()
        if not nodes:
            return 0

        # Build a map of normalized names to nodes
        name_groups: dict[str, list[dict]] = {}
        for node in nodes:
            normalized = self._normalize_name(node["name"])
            name_groups.setdefault(normalized, []).append(node)

        merge_count = 0

        # Known synonyms in the fusion domain
        known_synonyms = {
            "w7-x": "wendelstein 7-x",
            "w7x": "wendelstein 7-x",
            "w 7-x": "wendelstein 7-x",
            "magnetic field": "magnetic field strength",
            "qi": "quasi-isodynamic",
            "qa": "quasi-axisymmetric",
            "hts": "high-temperature superconductor",
            "ecrh": "electron cyclotron resonance heating",
            "nbi": "neutral beam injection",
            "mhd": "magnetohydrodynamics",
        }

        # Merge exact normalized duplicates
        for normalized, group in name_groups.items():
            if len(group) > 1:
                primary = group[0]
                for duplicate in group[1:]:
                    self._merge_nodes(primary["name"], duplicate["name"])
                    merge_count += 1

        # Merge known synonyms
        node_names = {n["name"].lower() for n in nodes}
        for alias, canonical in known_synonyms.items():
            if alias in node_names and canonical in node_names:
                self._merge_nodes(canonical, alias)
                merge_count += 1
                self._actions_log.append(
                    f"Merged synonym: '{alias}' → '{canonical}'"
                )

        return merge_count

    def _normalize_name(self, name: str) -> str:
        """Normalize an entity name for deduplication."""
        name = name.lower().strip()
        # Remove common suffixes/prefixes
        name = name.replace("the ", "").replace("a ", "")
        # Normalize whitespace
        name = " ".join(name.split())
        return name

    def _merge_nodes(self, keep_name: str, remove_name: str) -> None:
        """Merge two entity nodes, transferring all relationships to the kept node.

        Args:
            keep_name: Name of the entity to keep.
            remove_name: Name of the entity to remove.
        """
        try:
            with self._builder._driver.session() as session:
                # Transfer incoming relationships
                session.run(
                    """
                    MATCH (old:Entity {name: $remove})<-[r:RELATES]-(other:Entity)
                    MATCH (keep:Entity {name: $keep})
                    WHERE other.name <> $keep
                    MERGE (other)-[nr:RELATES {relation_type: r.relation_type}]->(keep)
                    DELETE r
                    """,
                    keep=keep_name,
                    remove=remove_name,
                )

                # Transfer outgoing relationships
                session.run(
                    """
                    MATCH (old:Entity {name: $remove})-[r:RELATES]->(other:Entity)
                    MATCH (keep:Entity {name: $keep})
                    WHERE other.name <> $keep
                    MERGE (keep)-[nr:RELATES {relation_type: r.relation_type}]->(other)
                    DELETE r
                    """,
                    keep=keep_name,
                    remove=remove_name,
                )

                # Delete the old node
                session.run(
                    "MATCH (old:Entity {name: $remove}) DETACH DELETE old",
                    remove=remove_name,
                )

            self._actions_log.append(f"Merged: '{remove_name}' → '{keep_name}'")
            logger.info(f"Merged entity '{remove_name}' into '{keep_name}'")

        except Exception as e:
            logger.error(f"Failed to merge '{remove_name}' → '{keep_name}': {e}")

    def _suggest_relationships(self) -> int:
        """Use heuristics (or LLM) to suggest missing relationships.

        Returns:
            Number of new relationships added.
        """
        if settings.use_vertex_ai and self._llm:
            return self._suggest_with_llm()
        return self._suggest_with_heuristics()

    def _suggest_with_llm(self) -> int:
        """Use LLM to infer missing relationships from existing entities."""
        nodes = self._queries.get_all_nodes()
        if len(nodes) < 2:
            return 0

        entity_list = ", ".join(
            f"{n['name']} ({n.get('type', '?')})" for n in nodes[:50]
        )

        prompt = f"""Given these scientific entities from a knowledge graph:
{entity_list}

Suggest up to 10 relationships that are likely true based on domain knowledge.
Return ONLY a JSON list:
[{{"source": "entity1", "relation": "relation_type", "target": "entity2"}}]

Use these relation types: tests, improves, depends_on, derived_from, related_to, uses

Only suggest relationships between entities in the list above. Be conservative — only suggest
relationships you are confident about."""

        try:
            response = self._llm.generate_content(
                prompt,
                generation_config={"temperature": 0.1, "max_output_tokens": 1024},
            )
            raw = response.text.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1]
                if raw.endswith("```"):
                    raw = raw[:-3]

            import json

            from src.extraction.entity_extractor import Relationship

            suggestions = json.loads(raw)
            count = 0
            for s in suggestions:
                rel = Relationship(**s)
                self._builder.create_relationship(rel)
                self._actions_log.append(
                    f"Added relationship: {rel.source} --[{rel.relation}]--> {rel.target}"
                )
                count += 1

            return count

        except Exception as e:
            logger.warning(f"LLM relationship suggestion failed: {e}")
            return self._suggest_with_heuristics()

    def _suggest_with_heuristics(self) -> int:
        """Use simple heuristics to add missing relationships."""
        nodes = self._queries.get_all_nodes()
        existing_edges = self._queries.get_all_edges()

        if len(nodes) < 2:
            return 0

        # Build set of existing edges for quick lookup
        existing = {
            (e["source"], e["relation"], e["target"]) for e in existing_edges
        }

        # Heuristic rules
        heuristic_rules = [
            # Devices test concepts
            ("device", "tests", "concept"),
            ("device", "tests", "experiment"),
            # Parameters influence concepts
            ("parameter", "related_to", "concept"),
            # Equations describe concepts
            ("equation", "describes", "concept"),
        ]

        from src.extraction.entity_extractor import Relationship

        count = 0
        nodes_by_type: dict[str, list[str]] = {}
        for n in nodes:
            t = n.get("type", "unknown")
            nodes_by_type.setdefault(t, []).append(n["name"])

        for source_type, relation, target_type in heuristic_rules:
            sources = nodes_by_type.get(source_type, [])
            targets = nodes_by_type.get(target_type, [])

            for src in sources[:5]:
                for tgt in targets[:5]:
                    if src != tgt and (src, relation, tgt) not in existing:
                        # Only add if they share context (both appeared in same chunks)
                        # For now, we're conservative and skip automatic additions
                        pass

        return count
