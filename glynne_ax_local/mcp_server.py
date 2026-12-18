"""
Servidor MCP (Model Context Protocol) 100% offline vía stdio (JSON-RPC 2.0).
Expone una única herramienta Code Mode (`run_memory_code`) para minimizar tokens y latencia.
Compatible con Claude Code (.mcp.json) y clientes MCP locales.
"""

import json
import sys
from typing import Any, Dict

from . import __version__
from .memory import MemoryGraphSDK, execute_code_mode

CODE_MODE_TOOL_DEF = {
    "name": "run_memory_code",
    "description": (
        "Executes Python in a local offline sandbox against the `mem` graph & Markdown SDK. "
        "Available methods:\n"
        "- mem.query(text, hops=1, limit=3) -> list of {id, category, content}\n"
        "- mem.read(node_id) -> str\n"
        "- mem.upsert(node_id, category, content, tags=[], links=[(rel, target)], score=1.0)\n"
        "- mem.link(source, relation, target)  # use relation='replaces' to deprecate old nodes\n"
        "- mem.prune(min_score=0.25) -> {removed, remaining_nodes}\n"
        "- mem.stats() -> {nodes, edges, memory_dir, map_path}\n"
        "Use print(...) to return output."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code using `mem` (no network, no filesystem outside ~/.glynne/memory).",
            }
        },
        "required": ["code"],
    },
}


def handle_mcp_request(req: Dict[str, Any], sdk: MemoryGraphSDK) -> Dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method", "")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "glynne-ax-local-memory", "version": __version__},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": [CODE_MODE_TOOL_DEF]},
        }

    if method == "tools/call":
        params = req.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name != "run_memory_code":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        res = execute_code_mode(str(args.get("code", "")), sdk=sdk)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                "isError": not res.get("ok", False),
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {},
    }


def serve_mcp_stdio() -> int:
    sdk = MemoryGraphSDK()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except Exception:
            continue
        if "id" not in req:
            # Notificación (ej. notifications/initialized) no requiere respuesta
            continue
        resp = handle_mcp_request(req, sdk=sdk)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0
