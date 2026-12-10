"""The one place that imports the MCP SDK's server class.

Every machine repo imports MCPServer from here, never from `mcp` directly,
and none of them declare "mcp" as their own dependency — only hpc-agent-core
does. mcp 2.0.0 renamed mcp.server.fastmcp.FastMCP to
mcp.server.mcpserver.MCPServer with no deprecation window, which broke every
consumer overnight because each one imported it independently and pinned (or
didn't pin) the SDK on its own. If the SDK's API surface moves again, this
file is the only one that needs to change.

The class exported here is the SDK's, plus one rule: a tool call naming an
argument the tool does not take is refused instead of silently dropped.
The SDK builds each tool's argument model with pydantic's default
extra="ignore", so a misspelt name — or a new argument sent to a server
still running code from before it existed — vanished without an error and
the tool ran with the default. The check overrides the public
`MCPServer.call_tool` (every wire call goes through it) and reads the
accepted names from the public `list_tools()` input schema, so it touches
no SDK internals. If that ever stops working it logs to stderr once and
falls back to the SDK's behaviour; it can never stop the server starting.

A second rule, for the listing: each tool's input schema is listed with its
`$ref`s inlined and `$defs` dropped (G89). With a `$ref` argument (a JobSpec
`spec`, hyogo's typed `md`), RiVault's models sent the argument as a
JSON-encoded string, 12 of 16 L1 misses for two of them on 2026-11-18; with
the definition inline they sent an object every time. Validation is
unchanged: the SDK checks calls against the same pydantic models.

yagura/mcp_server.py and hyogo/mcp_server.py, in their own repositories,
carry a deliberate copy of this check: the three import nothing from each
other. scripts/sibling_sync.py --check compares the copies when those
checkouts sit next to this one.
A third rule, for calls: a fixed-choice argument sent as a JSON-quoted
string (`'"top"'` for `top`) is unquoted, only when the unquoted text is one
of the schema's allowed values (L7-QLIT: Sonnet and RiVault models did it in
the l7-r5 loop); anything else is passed on unchanged, so the SDK's own check
still refuses it.
"""
import json
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer as _SDKServer

try:
    from mcp.server.mcpserver.exceptions import ToolError as _ArgumentError
except ImportError:  # the SDK turns any exception into an is_error result
    _ArgumentError = ValueError

__all__ = ["MCPServer"]

_warned = False
_warned_listing = False


def _inline_refs(schema: Any) -> Any:
    """`schema` with every local `#/$defs/<name>` reference replaced by that
    definition and `$defs` dropped. A recursive definition stays a `$ref`
    (and `$defs` is kept for it); anything else is returned unchanged."""
    if not isinstance(schema, dict) or not isinstance(schema.get("$defs"), dict):
        return schema
    defs = schema["$defs"]
    kept = False

    def walk(node: Any, seen: tuple[str, ...]) -> Any:
        nonlocal kept
        if isinstance(node, list):
            return [walk(x, seen) for x in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref[len("#/$defs/"):]
            if name in defs and name not in seen:
                rest = {k: walk(v, seen) for k, v in node.items() if k != "$ref"}
                return {**walk(defs[name], seen + (name,)), **rest}
            kept = True
            return dict(node)
        return {k: walk(v, seen) for k, v in node.items() if k != "$defs"}

    out = walk(schema, ())
    if kept:
        out["$defs"] = defs
    return out


def _unknown_argument_message(tools: list[Any], name: str,
                              arguments: dict[str, Any]) -> str | None:
    """The refusal for a call naming arguments `name` does not take, or None."""
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:  # unknown tool: the SDK's own error says so
        return None
    schema = tool.input_schema or {}
    props = schema.get("properties")
    if not isinstance(props, dict) or schema.get("additionalProperties"):
        return None  # the tool takes arbitrary arguments, or a shape we don't know
    unknown = [k for k in arguments if k not in props]
    if not unknown:
        return None
    takes = ", ".join(props) if props else "no arguments"
    return (f"{name} got unknown argument(s) {unknown}; it takes: {takes}. "
            "If the tool should have it, the server may be running old code: "
            "restart the session.")


def _allowed_values(prop: Any) -> list[Any]:
    """The fixed values a property schema allows (enum / const, also under
    anyOf / oneOf), or []."""
    if not isinstance(prop, dict):
        return []
    out = list(prop.get("enum") or [])
    if "const" in prop:
        out.append(prop["const"])
    for key in ("anyOf", "oneOf"):
        for sub in prop.get(key) or []:
            out += _allowed_values(sub)
    return out


def _unquote_choices(tools: list[Any], name: str,
                     arguments: dict[str, Any]) -> dict[str, Any]:
    """`arguments` with each JSON-quoted string that unquotes to one of its
    property's allowed values unquoted (L7-QLIT); the rest unchanged."""
    tool = next((t for t in tools if t.name == name), None)
    props = ((tool.input_schema or {}).get("properties") if tool else None) or {}
    out = dict(arguments)
    for k, v in arguments.items():
        if not (isinstance(v, str) and len(v) >= 2 and v[0] == v[-1] == '"'):
            continue
        allowed = _allowed_values(props.get(k))
        if not allowed or v in allowed:
            continue
        try:
            inner = json.loads(v)
        except ValueError:
            continue
        if isinstance(inner, str) and inner in allowed:
            out[k] = inner
    return out


class MCPServer(_SDKServer):
    """The SDK's MCPServer, refusing tool arguments a tool does not take and
    listing input schemas with their `$ref`s inlined."""

    async def list_tools(self):
        global _warned_listing
        tools = await super().list_tools()
        try:
            return [t.model_copy(update={"input_schema": _inline_refs(t.input_schema)})
                    for t in tools]
        except Exception as e:  # never let the rewrite break the listing
            if not _warned_listing:
                _warned_listing = True
                print(f"{type(self).__name__}: $ref inlining disabled ({e!r}); "
                      "tool schemas are listed as the SDK builds them", file=sys.stderr)
            return tools

    async def call_tool(self, name: str, arguments: dict[str, Any], *args: Any, **kwargs: Any):
        global _warned
        try:
            message = _unknown_argument_message(await self.list_tools(), name, arguments or {})
        except Exception as e:  # never let the check itself break a call
            message = None
            if not _warned:
                _warned = True
                print(f"{type(self).__name__}: unknown-argument check disabled ({e!r}); "
                      "unknown tool arguments will be ignored", file=sys.stderr)
        if message:
            raise _ArgumentError(message)
        try:
            arguments = _unquote_choices(await self.list_tools(), name, arguments or {})
        except Exception:  # never let the unquoting break a call: pass the call on as sent
            pass
        return await super().call_tool(name, arguments, *args, **kwargs)
