"""Stdio MCP server exposing torchoed tools."""

from mcp.server.fastmcp import FastMCP

from .tools import compare, evaluate, fit, generate, profile

mcp = FastMCP("torchoed")
for _fn in (generate, evaluate, compare, fit, profile):
    mcp.tool()(_fn)


def main() -> None:
    mcp.run()
