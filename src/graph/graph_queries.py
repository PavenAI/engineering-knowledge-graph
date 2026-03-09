"""Neo4j graph query operations for knowledge retrieval."""

import logging

from neo4j import GraphDatabase

from src.config import settings

logger = logging.getLogger(__name__)


class GraphQueryEngine:
    """Provides query operations against the Neo4j knowledge graph."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ):
        self._uri = uri or settings.neo4j_uri
        self._user = user or settings.neo4j_user
        self._password = password or settings.neo4j_password
        self._driver = None

    def connect(self):
        """Establish connection to Neo4j."""
        self._driver = GraphDatabase.driver(
            self._uri, auth=(self._user, self._password)
        )
        self._driver.verify_connectivity()
        logger.info(f"GraphQueryEngine connected to Neo4j at {self._uri}")

    def close(self):
        """Close the Neo4j connection."""
        if self._driver:
            self._driver.close()

    def get_all_nodes(self) -> list[dict]:
        """Return all entity nodes in the graph."""
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                RETURN e.name AS name, e.entity_type AS type,
                       elementId(e) AS id
                ORDER BY e.name
                """
            )
            return [dict(record) for record in result]

    def get_all_edges(self) -> list[dict]:
        """Return all relationships in the graph."""
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (source:Entity)-[r:RELATES]->(target:Entity)
                RETURN source.name AS source, r.relation_type AS relation,
                       target.name AS target
                ORDER BY source.name
                """
            )
            return [dict(record) for record in result]

    def search_nodes_fulltext(self, query: str, top_k: int = 10) -> list[dict]:
        """Search for entities using the Neo4j fulltext index.

        Falls back to CONTAINS matching if fulltext index is unavailable.

        Args:
            query: Search term to match against entity names.
            top_k: Maximum number of results to return.

        Returns:
            List of matching entity dicts with relevance scores.
        """
        with self._driver.session() as session:
            try:
                result = session.run(
                    """
                    CALL db.index.fulltext.queryNodes("entity_fulltext", $query)
                    YIELD node, score
                    RETURN node.name AS name, node.entity_type AS type,
                           elementId(node) AS id, score
                    ORDER BY score DESC
                    LIMIT $limit
                    """,
                    query=query,
                    limit=top_k,
                )
                results = [dict(record) for record in result]
                if results:
                    return results
            except Exception as e:
                logger.warning(
                    f"Fulltext search failed: {e}. Falling back to CONTAINS."
                )

        # Fallback to existing CONTAINS-based search
        return self.search_nodes(query)

    def search_nodes(self, query: str) -> list[dict]:
        """Search for entities by name using case-insensitive matching.

        Args:
            query: Search term to match against entity names.

        Returns:
            List of matching entity dicts.
        """
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($search_term)
                RETURN e.name AS name, e.entity_type AS type,
                       elementId(e) AS id
                ORDER BY e.name
                """,
                search_term=query,
            )
            return [dict(record) for record in result]

    def get_neighbors(self, entity_name: str) -> list[dict]:
        """Find all entities directly connected to a given entity.

        Args:
            entity_name: Name of the entity to find neighbors for.

        Returns:
            List of neighbor entities with relationship details.
        """
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity {name: toLower($name)})-[r:RELATES]-(neighbor:Entity)
                RETURN neighbor.name AS name, neighbor.entity_type AS type,
                       r.relation_type AS relation,
                       CASE WHEN startNode(r) = e THEN 'outgoing' ELSE 'incoming' END AS direction
                ORDER BY neighbor.name
                """,
                name=entity_name,
            )
            return [dict(record) for record in result]

    def get_subgraph(self, entity_name: str, depth: int = 2) -> dict:
        """Get an N-hop neighborhood subgraph around an entity.

        Args:
            entity_name: Center entity name.
            depth: Number of hops to traverse (default 2).

        Returns:
            Dict with 'nodes' and 'edges' lists.
        """
        with self._driver.session() as session:
            # Get nodes within N hops
            nodes_result = session.run(
                """
                MATCH (center:Entity {name: toLower($name)})
                CALL apoc.path.subgraphNodes(center, {maxLevel: $depth})
                YIELD node
                RETURN node.name AS name, node.entity_type AS type,
                       elementId(node) AS id
                """,
                name=entity_name,
                depth=depth,
            )

            try:
                nodes = [dict(record) for record in nodes_result]
            except Exception:
                # Fallback without APOC (simpler query for depth 1-2)
                nodes = self._get_subgraph_simple(session, entity_name, depth)
                edges = self._get_subgraph_edges_simple(session, entity_name, depth)
                return {"nodes": nodes, "edges": edges}

            # Get edges between those nodes
            node_names = [n["name"] for n in nodes]
            edges_result = session.run(
                """
                MATCH (s:Entity)-[r:RELATES]->(t:Entity)
                WHERE s.name IN $names AND t.name IN $names
                RETURN s.name AS source, r.relation_type AS relation,
                       t.name AS target
                """,
                names=node_names,
            )
            edges = [dict(record) for record in edges_result]

            return {"nodes": nodes, "edges": edges}

    def _get_subgraph_simple(
        self, session, entity_name: str, depth: int
    ) -> list[dict]:
        """Fallback subgraph query without APOC plugin."""
        if depth >= 2:
            result = session.run(
                """
                MATCH (center:Entity {name: toLower($name)})
                OPTIONAL MATCH (center)-[:RELATES*1..2]-(connected:Entity)
                WITH collect(DISTINCT connected) + collect(DISTINCT center) AS all_nodes
                UNWIND all_nodes AS node
                RETURN DISTINCT node.name AS name, node.entity_type AS type,
                       elementId(node) AS id
                """,
                name=entity_name,
            )
        else:
            result = session.run(
                """
                MATCH (center:Entity {name: toLower($name)})
                OPTIONAL MATCH (center)-[:RELATES]-(connected:Entity)
                WITH collect(DISTINCT connected) + collect(DISTINCT center) AS all_nodes
                UNWIND all_nodes AS node
                RETURN DISTINCT node.name AS name, node.entity_type AS type,
                       elementId(node) AS id
                """,
                name=entity_name,
            )
        return [dict(record) for record in result]

    def _get_subgraph_edges_simple(
        self, session, entity_name: str, depth: int
    ) -> list[dict]:
        """Fallback edges query without APOC plugin."""
        # Get all edges between nodes in the subgraph
        if depth >= 2:
            result = session.run(
                """
                MATCH (center:Entity {name: toLower($name)})
                OPTIONAL MATCH (center)-[:RELATES*1..2]-(connected:Entity)
                WITH collect(DISTINCT connected) + collect(DISTINCT center) AS all_nodes
                UNWIND all_nodes AS n
                WITH collect(n.name) AS names
                MATCH (s:Entity)-[r:RELATES]->(t:Entity)
                WHERE s.name IN names AND t.name IN names
                RETURN s.name AS source, r.relation_type AS relation,
                       t.name AS target
                """,
                name=entity_name,
            )
        else:
            result = session.run(
                """
                MATCH (center:Entity {name: toLower($name)})
                OPTIONAL MATCH (center)-[:RELATES]-(connected:Entity)
                WITH collect(DISTINCT connected) + collect(DISTINCT center) AS all_nodes
                UNWIND all_nodes AS n
                WITH collect(n.name) AS names
                MATCH (s:Entity)-[r:RELATES]->(t:Entity)
                WHERE s.name IN names AND t.name IN names
                RETURN s.name AS source, r.relation_type AS relation,
                       t.name AS target
                """,
                name=entity_name,
            )
        return [dict(record) for record in result]

    def get_entity_types(self) -> list[str]:
        """Get all distinct entity types in the graph."""
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                RETURN DISTINCT e.entity_type AS type
                ORDER BY type
                """
            )
            return [record["type"] for record in result if record["type"]]

    def get_entities_by_type(self, entity_type: str) -> list[dict]:
        """Get all entities of a specific type."""
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity {entity_type: toLower($type)})
                RETURN e.name AS name, e.entity_type AS type,
                       elementId(e) AS id
                ORDER BY e.name
                """,
                type=entity_type,
            )
            return [dict(record) for record in result]
