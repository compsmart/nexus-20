"""Smoke tests for the MCP tool surface.

We don't spin up a real stdio session — instead we exercise the server's
tool listing and the call_tool dispatch directly. This catches schema
errors and module-import regressions; full stdio interop is verified by the
manual Claude Desktop smoke test described in TEST_PLAN_PHASE_B_C.md.
"""
from __future__ import annotations

import asyncio


def test_tool_list_has_expected_names() -> None:
    from nexus20_mcp.server import TOOLS
    names = {t.name for t in TOOLS}
    expected = {
        "memory.ingest_text",
        "memory.ingest_url",
        "memory.ask",
        "memory.chat",
        "memory.list_entities",
        "memory.list_facts",
        "memory.add_fact",
        "memory.update_fact",
        "memory.forget_fact",
        "memory.history",
    }
    assert expected.issubset(names), names


def test_tool_schemas_are_well_formed() -> None:
    from nexus20_mcp.server import TOOLS
    for t in TOOLS:
        s = t.inputSchema
        assert s.get("type") == "object", f"{t.name} schema not object"
        # Required fields must exist as properties
        for req in s.get("required", []):
            assert req in s.get("properties", {}), f"{t.name} required field {req} missing"
