"""Generic OPNsense API passthrough tool.

Unlocks the entire OPNsense API long tail (interfaces, VPN CRUD, firmware,
d_nat port-forwards, plugin modules such as haproxy/acme/wireguard) without
weakening any of the server's existing safety guarantees.

Every call flows through the same blocklist check as every dedicated tool
(``OPNsenseAPI._check_blocklist``) and the same write gate
(``OPNsenseAPI.require_writes`` / ``config.allow_writes``). The path is
canonicalized first (URL-decoded, dot-segments collapsed, redundant slashes
removed) so the blocklist cannot be bypassed via encoding or traversal tricks.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import unquote

from fastmcp import Context

from opnsense_mcp.api_client import OPNsenseAPIError
from opnsense_mcp.server import get_api, mcp

# Serialized response payloads larger than this are truncated to protect the
# LLM context window.
_MAX_RESPONSE_BYTES = 50 * 1024

# Largest rowCount honored on a params dict — protects server/client memory
# against a caller (or LLM) requesting an absurdly large result set.
_MAX_ROW_COUNT = 5000

# Conservative WRITE-verb regex. If write=False and the command begins with one
# of these verbs the call is refused outright with instructions to pass
# write=True. Prefix-anchored (re.match) against the lowercased command token.
_WRITE_VERB_RE = re.compile(
    r"(add|set|del|delete|toggle|apply|reconfigure|import|flush|update|"
    r"restart|stop|start|reboot|create|remove|save|revert|cancel|upload|"
    r"install|patch|power|halt|kill|wipe|reset|disconnect|renew|release|"
    r"enable|disable|sign|revoke|generate|move|clear|activate|deactivate|"
    r"register|deregister|connect|upgrade|reinstall|reload|sync|resync|"
    r"restore|provision|deploy|run|trigger|boot)",
    re.IGNORECASE,
)

# Conservative READ-verb regex. OPNsense search/get-style endpoints are often
# POST (they take pagination payloads), so write=False + params is permitted to
# POST *only* when the command begins with one of these read verbs.
_READ_VERB_RE = re.compile(
    r"(search|get|list|status|info|export|dump|show|find|query|stats|download)",
    re.IGNORECASE,
)

# Path segments must be plain identifiers — nothing that could be interpreted
# as a URL query string, fragment, or shell/HTTP metacharacter.
_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# Key names whose VALUE is treated as a secret and redacted from responses:
# private keys (WireGuard/IPsec/TLS/CA), PSKs, passwords, and API secrets.
_SECRET_KEY_RE = re.compile(
    r"(priv_?key|privkey|private_?key|psk|pre_?shared_?key|passphrase|password|"
    r"passwd|secret|api_?secret|tls_?key|shared_?key)",
    re.IGNORECASE,
)


def _normalize_path(raw: str) -> str:
    """Canonicalize an API path so the blocklist cannot be bypassed.

    Repeatedly URL-decodes (defeating single and multi-layer percent-encoding),
    normalizes backslashes to forward slashes, then discards everything from
    the first ``?`` or ``#`` onward — a query string or fragment is never
    forwarded by this tool, and without this cut a suffix like
    ``?x=1``/``#frag`` (or their encoded forms ``%3F``/``%23``) would make the
    blocklist-checked string differ from the path httpx actually routes on
    (httpx parses ``?...`` as a query string and still hits the bare path).
    Remaining ``.``/``..`` segments and redundant slashes are then collapsed,
    and every surviving segment is validated against ``^[A-Za-z0-9_.-]+$`` —
    anything else (spaces, ``;``, ``&``, ``=``, NUL bytes, ...) raises. The
    result is that the string checked against the blocklist is guaranteed to
    be byte-identical to the path handed to the HTTP client.

    Args:
        raw: A raw ``module/controller/command`` path (possibly encoded).

    Returns:
        The canonical slash-joined path.

    Raises:
        OPNsenseAPIError: If any path segment contains a character outside
            ``[A-Za-z0-9_.-]``.
    """
    decoded = raw
    for _ in range(5):
        candidate = unquote(decoded)
        if candidate == decoded:
            break
        decoded = candidate

    decoded = decoded.replace("\\", "/")

    # Discard query string / fragment (see docstring — this is what closes
    # the blocklist bypass where the checked path and the routed path diverge).
    decoded = re.split(r"[?#]", decoded, maxsplit=1)[0]

    segments: list[str] = []
    for segment in decoded.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        if not _PATH_SEGMENT_RE.match(segment):
            msg = f"API path segment contains disallowed characters: {segment!r}"
            raise OPNsenseAPIError(msg)
        segments.append(segment)
    return "/".join(segments)


def _command_verb(command: str) -> str:
    """Extract the lowercased leading verb token from a command string.

    Decodes and collapses the command the same way as the full path so verb
    detection cannot be evaded by encoding or a ``../`` prefix.
    """
    normalized = _normalize_path(command)
    first = normalized.split("/", 1)[0] if normalized else ""
    return first.lower()


def _redact_secrets(obj: object) -> object:
    """Recursively redact secret-valued fields anywhere in a JSON structure.

    Walks dicts and lists. For any dict key whose lowercased name matches a
    known secret pattern (private keys — WireGuard/IPsec/TLS/CA —, PSKs,
    passphrases/passwords, API secrets, shared keys, ...) the VALUE is
    replaced with the literal string ``"***REDACTED***"``, regardless of its
    original type. Recurses into nested dicts/lists (e.g. a list of
    WireGuard peers each carrying their own ``psk``) so secrets cannot hide
    behind nesting.
    """
    if isinstance(obj, dict):
        redacted: dict[str, Any] = {}
        for key, value in obj.items():
            if isinstance(key, str) and _SECRET_KEY_RE.search(key.lower()):
                redacted[key] = "***REDACTED***"
            else:
                redacted[key] = _redact_secrets(value)
        return redacted
    if isinstance(obj, list):
        return [_redact_secrets(item) for item in obj]
    return obj


def _clamp_row_count(params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Clamp an oversized ``rowCount`` without mutating the caller's dict.

    Some OPNsense search endpoints will happily try to serialize an
    arbitrarily large result set if asked (e.g. ``rowCount=99999999``),
    which can exhaust server and/or client memory. If ``params`` carries a
    ``rowCount`` above ``_MAX_ROW_COUNT``, a shallow copy of ``params`` is
    returned with it clamped; ``params`` itself (the caller's object) is
    never modified in place.
    """
    if not isinstance(params, dict) or "rowCount" not in params:
        return params
    try:
        row_count = int(params["rowCount"])
    except (TypeError, ValueError):
        return params
    if row_count <= _MAX_ROW_COUNT:
        return params
    clamped = dict(params)
    clamped["rowCount"] = _MAX_ROW_COUNT
    return clamped


def _finalize(raw: object) -> dict[str, Any]:
    """Coerce an API response into a dict, redact secrets, and truncate oversized payloads.

    Non-dict JSON (lists, scalars) is wrapped as ``{"result": <value>}``.
    Before the size check, secret-valued fields (private keys, PSKs,
    passwords, API secrets, ...) are auto-redacted in place, recursively —
    see ``_redact_secrets``. Payloads whose JSON serialization (post-redaction)
    exceeds ~50KB are replaced with a truncated string plus
    ``_truncated``/``_original_size``/``_note`` markers; the truncated
    ``result`` field is opaque preview text, not parseable JSON.
    """
    result: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {"result": raw}

    redacted = _redact_secrets(result)
    if isinstance(redacted, dict):
        result = redacted

    serialized = json.dumps(result, default=str)
    if len(serialized) > _MAX_RESPONSE_BYTES:
        return {
            "_truncated": True,
            "_original_size": len(serialized),
            "_note": "payload truncated; contents are opaque preview text",
            "result": serialized[:_MAX_RESPONSE_BYTES],
        }
    return result


@mcp.tool()
async def opn_api_call(
    ctx: Context,
    module: str,
    controller: str,
    command: str,
    params: dict[str, Any] | None = None,
    write: bool = False,
) -> dict[str, Any]:
    """Call any OPNsense API endpoint directly (generic passthrough).

    This unlocks the entire OPNsense API long tail that the dedicated tools do
    not cover (interfaces, firmware, VPN CRUD, d_nat port-forwards, plugin
    modules like haproxy/acme/wireguard) while keeping every safety guarantee:
    the blocklist and the write gate apply exactly as they do everywhere else.

    OPNsense API paths are structured as ``module/controller/command``. On
    OPNsense 25.7+ and 26.x the command is snake_case (e.g. ``search_rule``);
    on older releases it is camelCase (e.g. ``searchRule``). You must supply the
    casing that matches the target firewall — this tool passes the command
    through verbatim (it does not auto-translate casing).

    Security precondition: this tool relies on OPNsense itself requiring an
    HTTP POST (``isPost()``) to perform any mutation, so a write=False GET
    cannot mutate state even if the write-verb heuristic below is evaded.

    Read examples (no writes enabled required):
      * List firewall rules (25.7+):
        module="firewall", controller="filter", command="search_rule",
        params={"current": 1, "rowCount": 100}
      * Firmware / update status:
        module="core", controller="firmware", command="status"
      * NAT port-forwards (DNAT):
        module="firewall", controller="d_nat", command="search_rule", params={}
      * Interface configuration detail:
        module="diagnostics", controller="interface",
        command="get_interface_config"

    Write example (requires write=True AND OPNSENSE_ALLOW_WRITES=true):
      * Reconfigure the WireGuard service after a change:
        module="wireguard", controller="service", command="reconfigure",
        write=True

    Args:
        ctx: FastMCP context (injected).
        module: API module, e.g. "firewall", "core", "wireguard".
        controller: API controller, e.g. "filter", "firmware", "service".
        command: API command, e.g. "search_rule", "status", "add_rule".
        params: Optional JSON body. For read/search endpoints that are POST
            (pagination), pass params (use {} to force the POST). For simple
            GET endpoints leave it None. If present, a "rowCount" above 5000
            is clamped to 5000 before the request is sent (a copy is made —
            your dict is never mutated) to bound response size/memory.
        write: Set True for mutating calls (add/set/del/toggle/apply/
            reconfigure/...). Requires OPNSENSE_ALLOW_WRITES=true on the server.

    Write gating:
      * write=False + params=None -> GET.
      * write=False + params + read-style command (search/get/list/status/
        info/export/dump/show/...) -> POST (search-as-read).
      * write=False + a write-verb command -> refused (tells you to pass
        write=True).
      * write=False + params + non-read command -> refused (any other POST
        needs write=True).
      * write=True -> POST, and only succeeds when OPNSENSE_ALLOW_WRITES=true.

    For firewall *filter* rule changes, prefer the dedicated tools that wrap the
    savepoint/auto-rollback safety net (opn_add_firewall_rule /
    opn_update_firewall_rule / opn_toggle_firewall_rule followed by
    opn_confirm_changes) rather than mutating firewall/filter through this
    passthrough, which has no rollback.

    Returns:
        The API response as a dict. Non-dict JSON is wrapped as {"result": ...}.
        Secret-valued fields (private keys, PSKs, passwords, API secrets, ...)
        are auto-redacted to "***REDACTED***", recursively, anywhere in the
        response. Oversized responses are truncated with
        _truncated/_original_size/_note markers.

    Raises:
        OPNsenseAPIError: On empty path components, a refused write, or an API
            error.
        BlockedEndpointError: If the resolved path is on the safety blocklist.
        WriteDisabledError: If write=True but OPNSENSE_ALLOW_WRITES is not set.
    """
    api = get_api(ctx)

    if not module.strip() or not controller.strip() or not command.strip():
        msg = "module, controller, and command must all be non-empty"
        raise OPNsenseAPIError(msg)

    # Never mutate the caller's dict — _clamp_row_count returns a shallow
    # copy when clamping is needed, or the original object unchanged.
    params = _clamp_row_count(params)

    path = _normalize_path(f"{module}/{controller}/{command}")
    if not path:
        msg = "Resolved API path is empty after normalization"
        raise OPNsenseAPIError(msg)

    # Hard, un-bypassable safety gate — identical to every dedicated tool.
    api._check_blocklist(path)

    verb = _command_verb(command)

    if write:
        # Same gate/error the dedicated write tools use.
        api.require_writes()
        raw = await api._request("POST", path, data=params)
        return _finalize(raw)

    if _WRITE_VERB_RE.match(verb):
        msg = (
            f"Command '{command}' looks like a write operation. Refusing to send "
            "it read-only. Pass write=True (and set OPNSENSE_ALLOW_WRITES=true) "
            "to perform a write."
        )
        raise OPNsenseAPIError(msg)

    if params is not None:
        if _READ_VERB_RE.match(verb):
            # Search/get-style POST carrying a pagination/filter payload.
            raw = await api._request("POST", path, data=params)
            return _finalize(raw)
        msg = (
            f"Refusing to POST a body to non-read command '{command}'. Only "
            "read/search commands (search*/get*/list*/status/info/export*/"
            "dump*/show*) may POST read-only; anything else requires write=True."
        )
        raise OPNsenseAPIError(msg)

    raw = await api._request("GET", path)
    return _finalize(raw)
