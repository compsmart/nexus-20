"""MCP server for nexus-20 memory.

Exposes 10 tools that wrap the existing WebState API. Same model that backs
the web UI — chat ingestion, structured query, entity/fact CRUD, history.

Run:
    python -m nexus20_mcp.server          # stdio transport (Claude Desktop)
    python -m nexus20_mcp.server --http   # HTTP/SSE transport (TODO)

Configure in claude_desktop_config.json:

    {
      "mcpServers": {
        "nexus20": {
          "command": "python",
          "args": ["-m", "nexus20_mcp.server"],
          "cwd": "D:/ai/agents/nexus-20"
        }
      }
    }
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types

# Make sure the repo's nexus20 is importable when run as `-m nexus20_mcp.server`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexus20.web import (  # noqa: E402
    DEFAULT_STORE_PATH,
    DEFAULT_TABLE_PATH,
    _load_state,
)

logger = logging.getLogger("nexus20_mcp")

# Single global state instance. The server is single-process; concurrent tool
# calls share the same in-memory HRR store (nexus20 is not currently
# thread-safe internally, but tool calls run serially under the asyncio
# scheduler so this is fine).
_state = None


def _get_state():
    global _state
    if _state is None:
        store_path = Path(os.environ.get("NEXUS20_STORE_PATH", str(DEFAULT_STORE_PATH)))
        table_path = Path(os.environ.get("NEXUS20_TABLE_PATH", str(DEFAULT_TABLE_PATH)))
        _state = _load_state(
            store_path, table_path,
            beam=int(os.environ.get("NEXUS20_BEAM", "4")),
            max_depth=int(os.environ.get("NEXUS20_MAX_DEPTH", "4")),
            probe_threshold=float(os.environ.get("NEXUS20_PROBE_THRESHOLD", "0.15")),
            abstain_threshold=float(os.environ.get("NEXUS20_ABSTAIN_THRESHOLD", "0.0")),
        )
    return _state


# ── tool definitions ────────────────────────────────────────────────────────

TOOLS: list[types.Tool] = [
    types.Tool(
        name="memory.ingest_text",
        description=(
            "Extract facts from free text and add them to the memory. "
            "Returns the number of triples extracted plus a preview list."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Free text containing facts to remember."},
                "domain": {"type": "string", "description": "Optional domain tag (e.g. 'web', 'chat')."},
                "source": {"type": "string", "description": "Optional source label."},
            },
            "required": ["text"],
        },
    ),
    types.Tool(
        name="memory.ingest_url",
        description="Fetch a URL (or Wikipedia article title) and ingest its facts.",
        inputSchema={
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "domain": {"type": "string"},
            },
            "required": ["url"],
        },
    ),
    types.Tool(
        name="memory.ask",
        description=(
            "Query the memory in natural language. Returns a structured answer "
            "(Answer / AnswerSet / ClarificationRequest) with full reasoning trace."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "session_id": {"type": "string", "description": "Optional conversation key for anaphora resolution."},
            },
            "required": ["question"],
        },
    ),
    types.Tool(
        name="memory.chat",
        description=(
            "One-shot chat-style turn. Auto-detects whether the user is making a "
            "statement (extract & remember) or asking a question (query). Threads "
            "the session_id for multi-turn anaphora."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "message": {"type": "string"},
                "session_id": {"type": "string"},
                "mode": {"type": "string", "enum": ["auto", "ingest", "ask"]},
            },
            "required": ["message"],
        },
    ),
    types.Tool(
        name="memory.list_entities",
        description="List all known entities (id, label, type, aliases).",
        inputSchema={"type": "object", "properties": {}},
    ),
    types.Tool(
        name="memory.list_facts",
        description="List facts, optionally filtered by subject_eid and/or relation.",
        inputSchema={
            "type": "object",
            "properties": {
                "subject_eid": {"type": "string"},
                "relation": {"type": "string"},
            },
        },
    ),
    types.Tool(
        name="memory.add_fact",
        description="Manually add a single (subject, relation, object) fact.",
        inputSchema={
            "type": "object",
            "properties": {
                "subject_eid": {"type": "string"},
                "relation": {"type": "string"},
                "object": {"type": "string"},
                "object_is_entity": {"type": "boolean"},
            },
            "required": ["subject_eid", "relation", "object"],
        },
    ),
    types.Tool(
        name="memory.update_fact",
        description="Patch an existing fact's relation or object.",
        inputSchema={
            "type": "object",
            "properties": {
                "subject_eid": {"type": "string"},
                "relation": {"type": "string"},
                "object_eid": {"type": "string"},
                "new_relation": {"type": "string"},
                "new_object": {"type": "string"},
                "new_object_is_entity": {"type": "boolean"},
            },
            "required": ["subject_eid", "relation", "object_eid"],
        },
    ),
    types.Tool(
        name="memory.forget_fact",
        description="Delete a single fact.",
        inputSchema={
            "type": "object",
            "properties": {
                "subject_eid": {"type": "string"},
                "relation": {"type": "string"},
                "object_eid": {"type": "string"},
            },
            "required": ["subject_eid", "relation", "object_eid"],
        },
    ),
    types.Tool(
        name="memory.history",
        description=(
            "Return the temporal history of facts about a subject — every assert, "
            "supersede, and retract event. Requires NEXUS20_TEMPORAL=1."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "subject_eid": {"type": "string"},
                "relation": {"type": "string"},
            },
            "required": ["subject_eid"],
        },
    ),
]


# ── server ──────────────────────────────────────────────────────────────────

server: Server = Server("nexus20")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return TOOLS


def _to_text(result: Any) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=json.dumps(result, indent=2, default=str))]


@server.call_tool()
async def call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
    arguments = arguments or {}
    state = _get_state()

    try:
        if name == "memory.ingest_text":
            return _to_text(state.ingest_text(arguments))

        if name == "memory.ingest_url":
            return _to_text(state.ingest_url(arguments))

        if name == "memory.ask":
            payload = {"question": arguments.get("question", "")}
            return _to_text(state.query_with_trace(payload))

        if name == "memory.chat":
            return _to_text(state.chat(arguments))

        if name == "memory.list_entities":
            return _to_text(state.entities())

        if name == "memory.list_facts":
            facts = state.facts()
            subj = arguments.get("subject_eid")
            rel = arguments.get("relation")
            if subj or rel:
                rows = facts.get("facts", [])
                if subj:
                    rows = [f for f in rows if f["subject_eid"] == subj]
                if rel:
                    rows = [f for f in rows if f["relation"] == rel]
                return _to_text({"total": len(rows), "facts": rows})
            return _to_text(facts)

        if name == "memory.add_fact":
            return _to_text(state.add_fact(arguments))

        if name == "memory.update_fact":
            return _to_text(state.patch_fact(arguments))

        if name == "memory.forget_fact":
            return _to_text(state.delete_fact(arguments))

        if name == "memory.history":
            log = state._get_event_log()
            events = log.history(
                subject=arguments["subject_eid"],
                relation=arguments.get("relation"),
            )
            return _to_text({
                "total": len(events),
                "events": [ev.to_json() for ev in events],
            })

        return _to_text({"error": f"unknown tool: {name}"})
    except Exception as exc:
        logger.exception("tool %s failed", name)
        return _to_text({"error": str(exc), "tool": name})


async def run_stdio() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nexus20-mcp")
    parser.add_argument("--http", action="store_true",
                        help="Run HTTP/SSE transport (not yet implemented)")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )

    if args.http:
        print("HTTP transport not yet implemented.", file=sys.stderr)
        return 2

    asyncio.run(run_stdio())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
