"""Offline authentication checks for both HTTP benchmark clients."""

import os
import subprocess
import sys
import urllib.parse
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import probe_credentials as creds
from scripts import prod_soak_test as soak
from scripts import vllm_parity_bench as parity


@pytest.mark.parametrize("script,option", [
    (soak, "--api-key-file"),
    (parity, "--q4-api-key-file"),
])
def test_direct_script_import_and_help(tmp_path, script, option):
    result = subprocess.run(
        [sys.executable, str(Path(script.__file__).resolve()), "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=True,
    )
    assert option in result.stdout


def test_import_from_scripts_directory():
    subprocess.run(
        [sys.executable, "-c", "import prod_soak_test, vllm_parity_bench"],
        cwd=Path(soak.__file__).parent, timeout=10, check=True,
    )


def test_probe_credentials_are_explicit_and_per_server(tmp_path, monkeypatch):
    monkeypatch.setenv("Q4_API_KEY", "do-not-inherit")
    monkeypatch.setenv("Q4_WATCHDOG_API_KEY_FILE", str(tmp_path / "missing"))
    assert soak.build_arg_parser().parse_args([]).api_key == ""
    q4_file = tmp_path / "q4 token"
    ref_file = tmp_path / "ref token"
    q4_file.write_bytes(b"q4-only\n")
    ref_file.write_bytes(b"ref-only")
    opts = soak.build_arg_parser().parse_args(["--api-key-file", str(q4_file)])
    client = soak.ProdSoakHarness(opts).client
    assert client.auth_header_line() == "Authorization: Bearer q4-only\r\n"
    assert soak.build_arg_parser().parse_args(["--api-key", "test-cli-key"]).api_key == "test-cli-key"

    args = ["--ref-url", "http://ref.invalid", "--q4-api-key-file", str(q4_file)]
    parser = parity.build_arg_parser()
    assert parser.parse_args(args).ref_api_key == ""
    opts = parser.parse_args([*args, "--ref-api-key-file", str(ref_file)])
    assert opts.q4_api_key == "q4-only"
    assert opts.ref_api_key == "ref-only"
    with pytest.raises(SystemExit):
        parser.parse_args([*args, "--q4-api-key", "other"])


@pytest.mark.parametrize("data", [None, b"", b"private data", b"private\nHeader: X", b"private\xff"])
def test_unreadable_or_malformed_token_is_rejected_without_echo(tmp_path, data, capsys):
    path = tmp_path / "key"
    if data is not None:
        path.write_bytes(data)
    with pytest.raises(SystemExit) as exc:
        soak.build_arg_parser().parse_args(["--api-key-file", str(path)])
    assert exc.value.code == 2
    assert "private" not in capsys.readouterr().err


@pytest.mark.parametrize("target", ["q4", "reference"])
def test_http_errors_do_not_echo_credentials(monkeypatch, target):
    conn = Mock()
    response = conn.getresponse.return_value
    response.status = 401
    response.read.return_value = b"Rejected Authorization: Bearer private-secret"
    response.getheaders.return_value = []
    if target == "q4":
        client = soak.HttpClient("http://mock.invalid", api_key="private-secret")
        monkeypatch.setattr(client, "_connect", lambda **_: conn)
        result = client.infer("/v1/completions", {})
    else:
        client = parity.OpenAIClient("http://mock.invalid", model="test", api_key="private-secret")
        monkeypatch.setattr(client, "_connect", lambda: conn)
        result = client.call("/v1/completions", {})
    assert conn.request.call_args.kwargs["headers"]["Authorization"] == "Bearer private-secret"
    assert result.status_code == 401
    assert "private-secret" not in result.error


def test_oversized_token_file_is_rejected(tmp_path, capsys):
    path = tmp_path / "huge.key"
    path.write_bytes(b"a" * (creds.MAX_TOKEN_BYTES + 1))
    os.chmod(path, 0o600)
    with pytest.raises(SystemExit) as exc:
        soak.build_arg_parser().parse_args(["--api-key-file", str(path)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "exceeds maximum allowed size" in err
    assert "aaaa" not in err


def test_wide_permission_token_file_warns_on_stderr(tmp_path, capsys):
    path = tmp_path / "wide.key"
    path.write_bytes(b"safe-token\n")
    os.chmod(path, 0o644)
    opts = soak.build_arg_parser().parse_args(["--api-key-file", str(path)])
    assert opts.api_key == "safe-token"
    err = capsys.readouterr().err
    assert "WARNING:" in err
    assert "0644" in err
    assert "chmod 0600" in err
    assert "safe-token" not in err

    os.chmod(path, 0o600)
    opts_strict = soak.build_arg_parser().parse_args(["--api-key-file", str(path)])
    assert opts_strict.api_key == "safe-token"
    assert capsys.readouterr().err == ""


def test_redact_handles_raw_and_url_encoded_tokens():
    secret = "sk+abc/def=123&xyz"
    encoded = urllib.parse.quote(secret, safe="")
    assert encoded != secret
    msg = f"err raw={secret} enc={encoded} other=ok"
    out = creds.redact(msg, secret)
    assert secret not in out
    assert encoded not in out
    assert out == "err raw=[REDACTED] enc=[REDACTED] other=ok"
    assert creds.redact("unchanged text", "") == "unchanged text"
    assert creds.redact("no match here", "other-secret") == "no match here"
