"""Allow running the MCP server with: python -m src.mcp"""

import asyncio

from src.mcp.server import main

asyncio.run(main())
