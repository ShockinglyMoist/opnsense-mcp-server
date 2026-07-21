"""Tests for the generic API passthrough tool (opn_api_call)."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from opnsense_mcp.api_client import (
    BlockedEndpointError,
    OPNsenseAPIError,
    WriteDisabledError,
)
from opnsense_mcp.tools.api_call import (
    _MAX_RESPONSE_BYTES,
    _command_verb,
    _finalize,
    _normalize_path,
    opn_api_call,
)


class TestNormalizePath:
    """Path canonicalization used by the blocklist gate."""

    def test_strips_leading_trailing_slashes(self):
        assert _normalize_path("/core/system/halt/") == "core/system/halt"

    def test_collapses_redundant_slashes(self):
        assert _normalize_path("core//system///halt") == "core/system/halt"

    def test_collapses_dot_segments(self):
        assert _normalize_path("core/system/foo/../halt") == "core/system/halt"

    def test_collapses_leading_dot_segments(self):
        assert _normalize_path("core/x/../system/halt") == "core/system/halt"

    def test_single_url_decode(self):
        assert _normalize_path("core/system/%68alt") == "core/system/halt"

    def test_double_url_decode(self):
        assert _normalize_path("core/system/%2568alt") == "core/system/halt"

    def test_encoded_slash_with_traversal(self):
        assert _normalize_path("core/x/..%2Fsystem%2Fhalt") == "core/system/halt"

    def test_backslashes_normalized(self):
        assert _normalize_path("core\\system\\halt") == "core/system/halt"


class TestCommandVerb:
    """Verb extraction cannot be evaded by encoding or traversal."""

    def test_camel_case(self):
        assert _command_verb("searchRule") == "searchrule"

    def test_snake_case(self):
        assert _command_verb("add_rule") == "add_rule"

    def test_traversal_prefix_stripped(self):
        assert _command_verb("../add_rule") == "add_rule"

    def test_url_encoded(self):
        assert _command_verb("%61dd_rule") == "add_rule"


class TestFinalize:
    """Response coercion, wrapping, and truncation."""

    def test_dict_passthrough(self):
        assert _finalize({"a": 1}) == {"a": 1}

    def test_list_wrapped(self):
        assert _finalize([1, 2, 3]) == {"result": [1, 2, 3]}

    def test_scalar_wrapped(self):
        assert _finalize("ok") == {"result": "ok"}

    def test_truncation(self):
        big = {"data": "x" * 60000}
        result = _finalize(big)
        assert result["_truncated"] is True
        assert result["_original_size"] > _MAX_RESPONSE_BYTES
        assert len(result["result"]) == _MAX_RESPONSE_BYTES
        assert "data" not in result


class TestOpnApiCallReads:
    """GET and search-as-read POST happy paths."""

    async def test_read_get_happy_path(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value={"product_version": "25.7.1"})
        result = await opn_api_call(mock_ctx, "core", "firmware", "status")
        mock_api._request.assert_called_once_with("GET", "core/firmware/status")
        assert result == {"product_version": "25.7.1"}

    async def test_search_post_as_read(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value={"rows": [], "total": 0})
        result = await opn_api_call(
            mock_ctx, "firewall", "filter", "search_rule", params={"current": 1}
        )
        mock_api._request.assert_called_once_with(
            "POST", "firewall/filter/search_rule", data={"current": 1}
        )
        assert result == {"rows": [], "total": 0}

    async def test_empty_params_forces_post_for_read(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value={"rows": []})
        await opn_api_call(mock_ctx, "firewall", "d_nat", "search_rule", params={})
        mock_api._request.assert_called_once_with(
            "POST", "firewall/d_nat/search_rule", data={}
        )

    async def test_unknown_verb_without_params_allowed_as_get(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value={"ok": True})
        await opn_api_call(mock_ctx, "some", "controller", "frobnicate")
        mock_api._request.assert_called_once_with("GET", "some/controller/frobnicate")


class TestOpnApiCallWriteGating:
    """Write-verb refusal and allow_writes enforcement."""

    async def test_write_verb_refused_without_write_flag(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError, match="write=True"):
            await opn_api_call(mock_ctx, "firewall", "filter", "add_rule")
        mock_api._request.assert_not_called()

    async def test_non_read_post_refused_without_write_flag(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError, match="write=True"):
            await opn_api_call(
                mock_ctx, "some", "controller", "frobnicate", params={"x": 1}
            )
        mock_api._request.assert_not_called()

    async def test_write_refused_when_allow_writes_false(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(WriteDisabledError, match="OPNSENSE_ALLOW_WRITES"):
            await opn_api_call(
                mock_ctx, "firewall", "filter", "add_rule", params={}, write=True
            )
        mock_api._request.assert_not_called()

    async def test_write_allowed_when_both_set(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock(return_value={"uuid": "abc", "result": "saved"})
        payload = {"rule": {"description": "test"}}
        result = await opn_api_call(
            mock_ctx_writes, "firewall", "d_nat", "add_rule", params=payload, write=True
        )
        mock_api_writes._request.assert_called_once_with(
            "POST", "firewall/d_nat/add_rule", data=payload
        )
        assert result == {"uuid": "abc", "result": "saved"}


class TestOpnApiCallBlocklist:
    """The safety blocklist must be impossible to bypass."""

    async def test_blocklist_exact(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx, "core", "system", "halt")
        mock_api._request.assert_not_called()

    async def test_blocklist_case_insensitive(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx, "Core", "System", "Halt")
        mock_api._request.assert_not_called()

    async def test_blocklist_trailing_slash(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx, "core", "system", "halt/")
        mock_api._request.assert_not_called()

    async def test_blocklist_dot_segment_traversal(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx, "core", "firmware", "x/../update")
        mock_api._request.assert_not_called()

    async def test_blocklist_url_encoded(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx, "core", "system", "%68alt")
        mock_api._request.assert_not_called()

    async def test_blocklist_double_url_encoded(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx, "core", "system", "%2568alt")
        mock_api._request.assert_not_called()

    async def test_blocklist_encoded_slash_traversal(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx, "core", "x", "..%2Fsystem%2Fhalt")
        mock_api._request.assert_not_called()

    async def test_blocklist_wins_over_write_flag(self, mock_api_writes, mock_ctx_writes):
        # Even with writes enabled, a blocked endpoint is refused first.
        mock_api_writes._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "update", write=True)
        mock_api_writes._request.assert_not_called()


class TestOpnApiCallResponseHandling:
    """Non-dict wrapping and truncation through the tool."""

    async def test_non_dict_list_wrapped(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value=[1, 2, 3])
        result = await opn_api_call(mock_ctx, "core", "firmware", "status")
        assert result == {"result": [1, 2, 3]}

    async def test_truncation_through_tool(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value={"data": "x" * 60000})
        result = await opn_api_call(mock_ctx, "core", "firmware", "status")
        assert result["_truncated"] is True
        assert result["_original_size"] > _MAX_RESPONSE_BYTES
        assert len(result["result"]) == _MAX_RESPONSE_BYTES


class TestOpnApiCallValidation:
    """Input validation."""

    async def test_empty_component_refused(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError, match="non-empty"):
            await opn_api_call(mock_ctx, "", "filter", "search_rule")
        mock_api._request.assert_not_called()


class TestOpnApiCallRegistration:
    """The passthrough tool is registered on the MCP server."""

    async def test_registered(self):
        from opnsense_mcp.server import mcp

        tools = await mcp.list_tools()
        assert "opn_api_call" in {t.name for t in tools}
