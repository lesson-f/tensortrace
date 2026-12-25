"""End-to-end deterministic tests for CLI commands and HTTP API using verified live snapshots."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tensortrace.cli import main as cli_main
from tensortrace.rpc import validate_rpc_endpoint
from tensortrace.server import create_server

SNAPSHOT_FINNEY = Path(__file__).resolve().parent.parent / "snapshots" / "finney_live_snapshot.json"


def test_cli_overview_inspect_blocks_debug_snapshot(capsys):
    assert SNAPSHOT_FINNEY.exists(), "Verified Finney snapshot must exist"

    rc = cli_main(["overview", "--network", "snapshot", "--top", "5", "--json"])
    assert rc == 0
    ov = json.loads(capsys.readouterr().out)
    assert ov["head"]["mode"] == "VERIFIED SNAPSHOT"
    assert ov["total_subnets"] >= 50
    assert len(ov["subnets"]) == 5

    rc = cli_main(["inspect", "1", "--network", "snapshot", "--json"])
    assert rc == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["subnet"]["netuid"] == 1
    assert 0 <= rep["health_score"] <= 100
    assert rep["total_neurons"] > 0

    rc = cli_main(["blocks", "--network", "snapshot", "--json"])
    assert rc == 0
    blk = json.loads(capsys.readouterr().out)
    assert len(blk["extrinsics"]) > 0

    rc = cli_main(["debug-tx", "1", "--network", "snapshot", "--action", "set_weights", "--json"])
    assert rc == 0
    dbg = json.loads(capsys.readouterr().out)
    assert dbg["netuid"] == 1
    assert dbg["status"] in ("PASS", "WILL_FAIL", "WARNING")


def test_http_server_endpoints_snapshot():
    httpd = create_server(host="127.0.0.1", port=0, network="snapshot")
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. HTML dashboard
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "TensorTrace" in html

        # 2. Health endpoint
        with urllib.request.urlopen(f"{base}/api/health") as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        # 3. Overview endpoint
        with urllib.request.urlopen(f"{base}/api/overview?network=snapshot") as resp:
            ov = json.loads(resp.read().decode("utf-8"))
            assert ov["head"]["mode"] == "VERIFIED SNAPSHOT"
            assert ov["summary"]["total_subnets"] >= 50

        # 4. Subnet inspect endpoint
        with urllib.request.urlopen(f"{base}/api/subnet/1?network=snapshot") as resp:
            rep = json.loads(resp.read().decode("utf-8"))
            assert rep["subnet"]["netuid"] == 1
            assert rep["total_neurons"] > 0

        # 5. Blocks endpoint
        with urllib.request.urlopen(f"{base}/api/blocks?network=snapshot&count=3") as resp:
            blk = json.loads(resp.read().decode("utf-8"))
            assert blk["total_extrinsics"] > 0

        # 6. POST debug-tx endpoint
        req = urllib.request.Request(
            f"{base}/api/debug-tx",
            data=json.dumps(
                {
                    "network": "snapshot",
                    "netuid": 1,
                    "action": "set_weights",
                    "error_text": "SettingWeightsTooFast",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            dbg = json.loads(resp.read().decode("utf-8"))
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert dbg["status"] == "WILL_FAIL"
            assert any("SettingWeightsTooFast" in c["check"] for c in dbg["checks"])

        # 7. SSRF protection: arbitrary http:// URLs in ?network= or POST body must be rejected (HTTP 400)
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/overview?network=http://127.0.0.1:9999/ssrf")
        assert exc_info.value.code == 400

        ssrf_post = urllib.request.Request(
            f"{base}/api/debug-tx",
            data=json.dumps({"network": "http://169.254.169.254/latest", "netuid": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_post:
            urllib.request.urlopen(ssrf_post)
        assert exc_post.value.code == 400

        # 8. Out-of-range u16 netuid must return HTTP 400
        with pytest.raises(urllib.error.HTTPError) as exc_netuid:
            urllib.request.urlopen(f"{base}/api/subnet/70000?network=snapshot")
        assert exc_netuid.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_validate_rpc_endpoint_ssrf_and_case_preservation():
    url = "https://entrypoint-finney.opentensor.ai:443/v2/AbCdEfKey"
    assert validate_rpc_endpoint(url, allow_private=False) == url
    with pytest.raises(ValueError):
        validate_rpc_endpoint("http://127.0.0.1:9944", allow_private=False)
    with pytest.raises(ValueError):
        validate_rpc_endpoint("http://localhost:9944", allow_private=False)
    with pytest.raises(ValueError):
        validate_rpc_endpoint("file:///etc/passwd", allow_private=True)
