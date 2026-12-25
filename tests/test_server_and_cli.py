"""End-to-end deterministic tests for CLI commands and HTTP API using verified live snapshots."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from tensortrace.cli import main as cli_main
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
            assert dbg["status"] == "WILL_FAIL"
            assert any("SettingWeightsTooFast" in c["check"] for c in dbg["checks"])
    finally:
        httpd.shutdown()
        httpd.server_close()
