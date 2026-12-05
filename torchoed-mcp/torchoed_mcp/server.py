"""Stdio MCP server exposing torchoed tools."""

from mcp.server.fastmcp import FastMCP

from .tools import compare, evaluate, fit, generate, profile, studio

mcp = FastMCP("torchoed")
for _fn in (generate, evaluate, compare, fit, profile, studio):
    mcp.tool()(_fn)


def main() -> None:
    mcp.run()
