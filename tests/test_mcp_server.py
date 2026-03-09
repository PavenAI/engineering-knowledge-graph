"""Tests for the MCP server tools and resources."""

import json

import pytest
from unittest.mock import MagicMock, patch


class TestMCPTools:
    @pytest.mark.asyncio
    async def test_list_tools_returns_all_tools(self):
        from src.mcp.server import list_tools

        tools = await list_tools()
        tool_names = {t.name for t in tools}
        assert "query_knowledge_graph" in tool_names
        assert "search_entities" in tool_names
        assert "get_entity_neighbors" in tool_names
        assert "ingest_document" in tool_names
        assert "get_graph_stats" in tool_names
        assert len(tools) == 5

    @pytest.mark.asyncio
    async def test_search_entities_tool(self):
        from src.mcp import server as mcp_module

        mock_queries = MagicMock()
        mock_queries.search_nodes.return_value = [
            {"name": "stellarator", "type": "device", "id": "1"}
        ]
        mock_queries.get_neighbors.return_value = [
            {"name": "plasma confinement", "type": "concept", "relation": "uses"}
        ]
        mcp_module._graph_queries = mock_queries

        result = await mcp_module.call_tool("search_entities", {"query": "stellarator"})
        assert len(result) == 1
        data = json.loads(result[0].text)
        assert data[0]["name"] == "stellarator"
        assert len(data[0]["neighbors"]) == 1

    @pytest.mark.asyncio
    async def test_get_entity_neighbors_tool(self):
        from src.mcp import server as mcp_module

        mock_queries = MagicMock()
        mock_queries.get_neighbors.return_value = [
            {"name": "magnetic confinement", "type": "concept", "relation": "uses", "direction": "outgoing"}
        ]
        mcp_module._graph_queries = mock_queries

        result = await mcp_module.call_tool("get_entity_neighbors", {"entity_name": "stellarator"})
        data = json.loads(result[0].text)
        assert data[0]["name"] == "magnetic confinement"

    @pytest.mark.asyncio
    async def test_get_graph_stats_tool(self):
        from src.mcp import server as mcp_module

        mock_builder = MagicMock()
        mock_builder.get_stats.return_value = {"nodes": 10, "relationships": 15}
        mcp_module._graph_builder = mock_builder

        result = await mcp_module.call_tool("get_graph_stats", {})
        data = json.loads(result[0].text)
        assert data["nodes"] == 10
        assert data["relationships"] == 15

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self):
        from src.mcp import server as mcp_module

        result = await mcp_module.call_tool("nonexistent_tool", {})
        assert "Unknown tool" in result[0].text

    @pytest.mark.asyncio
    async def test_query_tool_no_engine(self):
        from src.mcp import server as mcp_module

        mcp_module._query_engine = None
        result = await mcp_module.call_tool("query_knowledge_graph", {"question": "test"})
        assert "not available" in result[0].text


class TestMCPResources:
    @pytest.mark.asyncio
    async def test_list_resources(self):
        from src.mcp.server import list_resources

        resources = await list_resources()
        uris = {str(r.uri) for r in resources}
        assert "kg://entities" in uris
        assert "kg://stats" in uris
        assert "kg://entity-types" in uris

    @pytest.mark.asyncio
    async def test_read_stats_resource(self):
        from src.mcp import server as mcp_module

        mock_builder = MagicMock()
        mock_builder.get_stats.return_value = {"nodes": 42, "relationships": 100}
        mcp_module._graph_builder = mock_builder

        result = await mcp_module.read_resource("kg://stats")
        data = json.loads(result)
        assert data["nodes"] == 42

    @pytest.mark.asyncio
    async def test_read_unknown_resource(self):
        from src.mcp import server as mcp_module

        result = await mcp_module.read_resource("kg://unknown")
        data = json.loads(result)
        assert "error" in data
