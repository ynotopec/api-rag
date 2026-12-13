# api-rag

Minimal OpenAI-compatible RAG API with token auth and MCP server.

## MCP Server

A `mcp_wrapper/` subdirectory wraps the RAG API as an MCP server so other agents and tools can call it programmatically.

### Tools exposed

| Tool | Description |
|------|-------------|
| `rag_chat` | Query the RAG knowledge base via `/v1/chat/completions` |
| `rag_health` | Health check — returns status and vector count |
| `rag_list_models` | List available RAG models |
| `rag_get_extract` | Retrieve a stored source extract by ID |

### Configuration

```bash
# Point to your RAG service
export RAG_API_URL=http://localhost:8080

# Auth token for the RAG service (falls back to API_AUTH_TOKEN)
export RAG_AUTH_TOKEN=your-token-here

# SSE mode only (default for stdio)
export MCP_HOST=0.0.0.0
export MCP_PORT=8085
```

### Running

```bash
# Stdio transport (default — used by Hermes config.yaml)
source run-mcp.sh

# HTTP/SSE transport (for OpenWebUI or remote clients)
source run-mcp.sh --sse
```

### Hermes config.yaml integration

Add to your `~/.hermes/config.yaml` under `mcp_servers`:

```yaml
mcp_servers:
  api-rag:
    command: "bash"
    args: ["/home/ai-agent/work/api-rag/run-mcp.sh"]
    env:
      RAG_API_URL: "http://localhost:8080"
      RAG_AUTH_TOKEN: "your-token"
```

Tools will be registered as `mcp_api_rag_rag_chat`, `mcp_api_rag_rag_health`, etc.

### OpenWebUI integration

Run with `--sse` and add the SSE endpoint URL to OpenWebUI → Admin → Integrations → MCP Servers.

## Start

```bash
./install.sh
nano .env
source run.sh 0.0.0.0 8080
```

The installer is idempotent and uses `uv` inside `~/venv/api-rag` (or `~/venv/<project-dir>` if you rename the directory).

## Required `.env`

```bash
OPENAI_API_BASE=http://localhost:8000/v1
OPENAI_API_KEY=changeme-upstream-token
API_AUTH_TOKEN=changeme-inbound-token
UPSTREAM_MODEL_RAG=gpt-4o-mini
MODEL_RAG=ai-rag
```

Copy `.env.example` for the important optional defaults.

Unless overridden, responses omit chunks, structured citations, and the plain
source footer. These request defaults can be changed globally with
`DEFAULT_INCLUDE_CHUNKS`, `DEFAULT_INCLUDE_CITATIONS`, and
`DEFAULT_INCLUDE_SOURCES`.

## API

Popular OpenAI-compatible endpoints:

* `GET /healthz`
* `GET /v1/models`
* `POST /v1/chat/completions`

Authentication for chat accepts either:

* `Authorization: Bearer <API_AUTH_TOKEN>`
* `X-API-Key: <API_AUTH_TOKEN>`

Example:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer changeme-inbound-token" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ai-rag",
    "messages": [{"role": "user", "content": "Answer using the knowledge base."}]
  }'
```

## Documents

By default the API reads `wiki.txt` and writes the FAISS index to `vectorstore_db/`.
For multiple files or directories, set:

```bash
INGESTION_TEXT_PATHS=docs,README.md
RAG_FORCE_REBUILD=true
```

Documents are split hierarchically: small chunks are stored in the FAISS and
BM25 indexes for precise matching, while each large parent is stored once in
`parents.pkl`. Small results are ranked first and then expanded to their parent
context for complete procedures. The sizes and overlaps are configurable:

```bash
CHUNK_BIG_SIZE=4000
CHUNK_SMALL_SIZE=500
CHUNK_BIG_OVERLAP=0
CHUNK_SMALL_OVERLAP=0
```

`CHUNK_SMALL_SIZE` must not exceed `CHUNK_BIG_SIZE`, and each overlap must be
smaller than its corresponding chunk size. The legacy `CHUNK_SIZE` and
`CHUNK_OVERLAP` variables remain supported as fallbacks for the small chunks.
Changing a chunk setting automatically rebuilds an existing index.

Hybrid dense/lexical retrieval is enabled by default. BGE-M3 handles semantic
matches while BM25 improves exact matching for variables, commands, paths,
versions, and error codes:

```bash
ENABLE_HYBRID_SEARCH=true
BM25_K=6
```

Set `ENABLE_HYBRID_SEARCH=false` only when dense-only retrieval is desired.
Each dense and lexical ranking contributes independently to reciprocal rank
fusion. BM25 results without a matching term are discarded. Identical text in
different parents stays distinct through reranking. Prompts and citations
preserve line breaks and indentation from the indexed chunks.

Short queries such as `RAG_TOP_K` and `erreur 503` search the index. By default
only a small set of standalone greetings and thanks bypass retrieval. Set
`ENABLE_QUERY_CLASSIFICATION=false` to search on every request.

Reranking is enabled by default with the external
`BAAI/bge-reranker-v2-m3` model.

## H100 / DGX Spark notes

For accelerator servers, keep embedding and reranking behind your OpenAI-compatible backend (for example vLLM) when possible:

```bash
EMBEDDING_BACKEND=external
EMBEDDINGS_API_BASE=http://localhost:8000/v1
RERANKING_BACKEND=external
RERANKING_API_BASE=http://localhost:8000/v1
```

If this API must load local models, use CUDA:

```bash
EMBEDDING_BACKEND=local
EMBEDDING_DEVICE=cuda
RERANKING_BACKEND=local
RERANKER_DEVICE=cuda
```

`run.sh` sets safe default CUDA/PyTorch environment variables and can be used directly by systemd:

```ini
[Service]
WorkingDirectory=/workspace/api-rag
ExecStart=/workspace/api-rag/run.sh 0.0.0.0 8080
Restart=always
```
