"""MCP server wrapping the api-rag RAG service — minimal version.

Works with mcp 1.x (required by mcpo bridge for OpenWebUI).

Usage
-----
  python -m mcp_wrapper.main                  # stdio (Hermes config.yaml)
  python -m mcp_wrapper.main --sse            # HTTP/SSE (OpenWebUI / mcpo)

Required env vars
-----------------
  RAG_API_URL      base URL of the RAG service       (default http://localhost:8080)
  RAG_AUTH_TOKEN    Bearer token for the RAG service  (default changeme)
  MCP_PORT          SSE listen port                   (default 8085)

Tools exposed
-------------
  rag_chat       – query the RAG knowledge base
  rag_health     – health check
  rag_list_models – list available models
  rag_get_extract – retrieve a source extract by ID
"""

from __future__ import annotations

import os
import json
import httpx

from mcp.server.fastmcp import FastMCP

# ── Configuration ──────────────────────────────────────────────────

RAG_API_URL: str = os.getenv("RAG_API_URL", "http://localhost:8080")
RAG_AUTH_TOKEN: str = os.getenv("RAG_AUTH_TOKEN", "changeme")
MCP_PORT: int = int(os.getenv("MCP_PORT", "8085"))


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {RAG_AUTH_TOKEN}", "Content-Type": "application/json"}


# ── MCP App ─────────────────────────────────────────────────────────

mcp = FastMCP(
    name="api-rag",
    instructions="Minimal MCP wrapper for api-rag RAG service.",
    host="0.0.0.0",
    port=MCP_PORT,
    sse_path="/sse",
    message_path="/messages",
)


@mcp.tool()
async def rag_chat(query: str, stream: bool = False) -> str:
    """Query the RAG knowledge base (chat/completions)."""
    if not query:
        return "Error: 'query' is required."

    payload = {
        "model": "ai-rag",
        "messages": [{"role": "user", "content": query}],
        "stream": stream,
    }
    url = f"{RAG_API_URL}/v1/chat/completions"

    if stream:
        lines: list[str] = []
        try:
            with httpx.Client(timeout=120.0) as client:
                with client.stream("POST", url, json=payload, headers=_auth_headers()) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            lines.append(line[6:])
        except Exception as exc:
            return f"Stream error: {exc}"
        return "\n\n".join(lines) if lines else "No data."

    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(url, json=payload, headers=_auth_headers())
            resp.raise_for_status()
            data = resp.json()
        if data.get("choices"):
            return data["choices"][0].get("message", {}).get("content", "")
        return json.dumps(data, ensure_ascii=False)
    except Exception as exc:
        return f"Error: {exc}"


@mcp.tool()
async def rag_health() -> str:
    """Check RAG service health."""
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{RAG_API_URL}/healthz")
            resp.raise_for_status()
            return json.dumps(resp.json(), indent=2)
    except Exception as exc:
        return f"Error: {exc}"


@mcp.tool()
async def rag_list_models() -> str:
    """List available RAG models."""
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{RAG_API_URL}/v1/models")
            resp.raise_for_status()
            return json.dumps(resp.json(), indent=2)
    except Exception as exc:
        return f"Error: {exc}"


@mcp.tool()
async def rag_get_extract(extract_id: str) -> str:
    """Retrieve a stored source extract by ID."""
    if not extract_id:
        return "Error: 'extract_id' required."
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{RAG_API_URL}/extract/{extract_id}")
            resp.raise_for_status()
            return json.dumps(resp.json(), indent=2)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return f"Not found: extract '{extract_id}'"
        return f"HTTP {exc.response.status_code}: {exc.response.text[:300]}"
    except Exception as exc:
        return f"Error: {exc}"


# ── Entry point ────────────────────────────────────────────────────

def _run_sse():
    """Run the MCP server in SSE mode (HTTP)."""
    import uvicorn
    app = mcp.sse_app()
    uvicorn.run(app, host="0.0.0.0", port=MCP_PORT, log_level="info")


if __name__ == "__main__":
    import sys
    if "--sse" in sys.argv:
        _run_sse()
    else:
        import asyncio
        asyncio.run(mcp.run_stdio_async())
