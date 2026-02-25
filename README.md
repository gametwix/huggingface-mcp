# huggingface-mcp

MCP server for Hugging Face tools built with FastMCP.

## Run with uv

1. Install `uv`.
2. Sync dependencies:

```bash
uv sync
```

3. Run MCP server in stdio mode (recommended for Codex):

```bash
uv run huggingface-mcp
```

## Transport options

By default the server uses `stdio` transport.

Environment variables:

- `MCP_TRANSPORT`: `stdio` (default), `http`, `streamable-http`, `sse`
- `MCP_PORT`: port for HTTP-like transports (default: `8000`)

Example HTTP run:

```bash
MCP_TRANSPORT=streamable-http MCP_PORT=8000 uv run huggingface-mcp
```

## Codex MCP config example

Use stdio mode:

```json
{
  "mcpServers": {
    "huggingface": {
      "command": "uv",
      "args": ["run", "huggingface-mcp"],
      "cwd": "/Users/pavel/Code/huggingface-mcp"
    }
  }
}
```

Or connect to a running HTTP server:

```json
{
  "mcpServers": {
    "huggingface": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8000/mcp"
    }
  }
}
```
