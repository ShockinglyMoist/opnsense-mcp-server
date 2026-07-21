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

    # --- F1: query string / fragment / control-char bypass hardening ---

    def test_query_string_stripped(self):
        assert _normalize_path("core/firmware/poweroff?x=1") == "core/firmware/poweroff"

    def test_fragment_stripped(self):
        assert _normalize_path("core/firmware/poweroff#frag") == "core/firmware/poweroff"

    def test_encoded_question_mark_stripped(self):
        assert _normalize_path("core/firmware/poweroff%3Fx=1") == "core/firmware/poweroff"

    def test_encoded_hash_stripped(self):
        assert _normalize_path("core/firmware/poweroff%23frag") == "core/firmware/poweroff"

    def test_fragment_before_query_both_stripped(self):
        assert _normalize_path("core/firmware/poweroff#frag?x=1") == "core/firmware/poweroff"

    def test_space_in_segment_rejected(self):
        with pytest.raises(OPNsenseAPIError):
            _normalize_path("core/firmware/power off")

    def test_semicolon_in_segment_rejected(self):
        with pytest.raises(OPNsenseAPIError):
            _normalize_path("core/firmware/poweroff;rm")

    def test_ampersand_in_segment_rejected(self):
        with pytest.raises(OPNsenseAPIError):
            _normalize_path("core/firmware/poweroff&x=1")

    def test_equals_in_segment_rejected(self):
        with pytest.raises(OPNsenseAPIError):
            _normalize_path("core/firmware/x=1")

    def test_null_byte_rejected(self):
        with pytest.raises(OPNsenseAPIError):
            _normalize_path("core/firmware/power%00off")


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

    def test_truncation_includes_opaque_preview_note(self):
        """F6: the truncated field must be clearly labeled as opaque preview text."""
        big = {"data": "x" * 60000}
        result = _finalize(big)
        assert result["_note"] == "payload truncated; contents are opaque preview text"


class TestFinalizeSecretRedaction:
    """F3: secret-valued fields must never leak through the passthrough."""

    def test_redacts_top_level_secret_fields(self):
        raw = {
            "privkey": "AAAA_super_secret_wg_key",
            "psk": "preshared-secret",
            "password": "hunter2",
            "hostname": "fw1",
        }
        result = _finalize(raw)
        assert result["privkey"] == "***REDACTED***"
        assert result["psk"] == "***REDACTED***"
        assert result["password"] == "***REDACTED***"
        assert result["hostname"] == "fw1"

    def test_redacts_nested_secret_fields_in_list(self):
        raw = {
            "peers": [
                {"name": "peer1", "privatekey": "abc123", "endpoint": "1.2.3.4"},
                {"name": "peer2", "presharedkey": "def456", "endpoint": "5.6.7.8"},
            ],
        }
        result = _finalize(raw)
        assert result["peers"][0]["privatekey"] == "***REDACTED***"
        assert result["peers"][0]["name"] == "peer1"
        assert result["peers"][0]["endpoint"] == "1.2.3.4"
        assert result["peers"][1]["presharedkey"] == "***REDACTED***"
        assert result["peers"][1]["endpoint"] == "5.6.7.8"

    def test_redacts_ipsec_cert_and_auth_secret_fields(self):
        raw = {
            "ipsec": {"pre_shared_key": "topsecretpsk"},
            "cert": {"tls_key": "-----BEGIN PRIVATE KEY-----..."},
            "ca": {"private_key": "-----BEGIN PRIVATE KEY-----..."},
            "ldap": {"bindpasswd": "adminpass"},
            "api": {"api_secret": "abcdef0123456789"},
        }
        result = _finalize(raw)
        assert result["ipsec"]["pre_shared_key"] == "***REDACTED***"
        assert result["cert"]["tls_key"] == "***REDACTED***"
        assert result["ca"]["private_key"] == "***REDACTED***"
        assert result["ldap"]["bindpasswd"] == "***REDACTED***"
        assert result["api"]["api_secret"] == "***REDACTED***"

    def test_non_secret_fields_untouched(self):
        raw = {"uuid": "abc-123", "enabled": "1", "description": "test rule"}
        result = _finalize(raw)
        assert result == raw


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

    @pytest.mark.parametrize(
        "verb",
        [
            "upgrade",
            "reinstall",
            "reload",
            "sync",
            "resync",
            "restore",
            "provision",
            "deploy",
            "run",
            "trigger",
            "boot",
        ],
    )
    async def test_extended_write_verbs_refused_without_write_flag(self, mock_api, mock_ctx, verb):
        """F4: newly added write verbs must be refused read-only, like the original set."""
        mock_api._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError, match="write=True"):
            await opn_api_call(mock_ctx, "some", "controller", verb)
        mock_api._request.assert_not_called()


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

    # --- F2: core/firmware/reboot and .../reinstall are real destructive actions ---

    async def test_firmware_reboot_blocked(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "reboot", write=True)
        mock_api_writes._request.assert_not_called()

    async def test_firmware_reinstall_blocked(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(BlockedEndpointError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "reinstall", write=True)
        mock_api_writes._request.assert_not_called()


class TestOpnApiCallBlocklistBypassHardening:
    """F1: a ?query/#fragment (raw or percent-encoded) or a control character
    embedded in the command must never let a call reach _request — either
    the blocklist still catches the now-cleaned path, or the invalid
    character is refused outright.
    """

    async def test_poweroff_with_query_string_blocked(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "poweroff?x", write=True)
        mock_api_writes._request.assert_not_called()

    async def test_poweroff_with_fragment_blocked(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "poweroff#f", write=True)
        mock_api_writes._request.assert_not_called()

    async def test_poweroff_with_encoded_query_string_blocked(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "poweroff%3Fx", write=True)
        mock_api_writes._request.assert_not_called()

    async def test_poweroff_with_encoded_fragment_blocked(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "poweroff%23f", write=True)
        mock_api_writes._request.assert_not_called()

    async def test_command_with_space_refused(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "power off", write=True)
        mock_api_writes._request.assert_not_called()

    async def test_command_with_semicolon_refused(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock()
        with pytest.raises(OPNsenseAPIError):
            await opn_api_call(mock_ctx_writes, "core", "firmware", "poweroff;x", write=True)
        mock_api_writes._request.assert_not_called()


class TestOpnApiCallRowCountClamp:
    """F5: an absurdly large rowCount must be clamped, and the caller's dict
    must never be mutated in place.
    """

    async def test_huge_row_count_clamped_to_5000(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value={"rows": [], "total": 0})
        caller_params = {"current": 1, "rowCount": 99999999}

        await opn_api_call(
            mock_ctx, "firewall", "filter", "search_rule", params=caller_params
        )

        mock_api._request.assert_called_once_with(
            "POST", "firewall/filter/search_rule", data={"current": 1, "rowCount": 5000}
        )
        # The caller's original dict must be untouched.
        assert caller_params == {"current": 1, "rowCount": 99999999}

    async def test_row_count_within_limit_passed_through_unmodified(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(return_value={"rows": [], "total": 0})
        caller_params = {"current": 1, "rowCount": 100}

        await opn_api_call(
            mock_ctx, "firewall", "filter", "search_rule", params=caller_params
        )

        mock_api._request.assert_called_once_with(
            "POST", "firewall/filter/search_rule", data={"current": 1, "rowCount": 100}
        )

    async def test_row_count_clamped_on_write_path_too(self, mock_api_writes, mock_ctx_writes):
        mock_api_writes._request = AsyncMock(return_value={"result": "saved"})
        caller_params = {"rowCount": 10_000_000}

        await opn_api_call(
            mock_ctx_writes, "firewall", "filter", "add_rule", params=caller_params, write=True
        )

        mock_api_writes._request.assert_called_once_with(
            "POST", "firewall/filter/add_rule", data={"rowCount": 5000}
        )
        assert caller_params == {"rowCount": 10_000_000}


class TestOpnApiCallSecretRedactionEndToEnd:
    """F3: secrets must be redacted through the full opn_api_call path, too."""

    async def test_wireguard_show_response_redacted(self, mock_api, mock_ctx):
        mock_api._request = AsyncMock(
            return_value={
                "interfaces": [
                    {"name": "wg0", "privkey": "SECRETKEYDATA", "pubkey": "PUBLICKEYOK"},
                ],
            }
        )
        result = await opn_api_call(mock_ctx, "wireguard", "service", "show")
        assert result["interfaces"][0]["privkey"] == "***REDACTED***"
        assert result["interfaces"][0]["pubkey"] == "PUBLICKEYOK"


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
