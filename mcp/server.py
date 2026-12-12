"""Stdio launcher for the CountOnce MCP server (same as the ``countonce-mcp`` console script).

    python mcp/server.py

Environment: COUNTONCE_API_URL, COUNTONCE_API_KEY. See docs/MCP.md.
"""

from countonce.mcp_tool import main

if __name__ == "__main__":
    main()
