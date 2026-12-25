"""Live integration tests against REAL Bittensor Finney Mainnet & Testnet RPC.

Automatically skipped if `TENSORTRACE_OFFLINE=1` is set in the environment.
"""

from __future__ import annotations

import os
import pytest

from tensortrace.analyzer import analyze_subnet
from tensortrace.debugger import diagnose_weight_tx
from tensortrace.rpc import SubtensorClient

pytestmark = pytest.mark.skipif(
    os.environ.get("TENSORTRACE_OFFLINE") == "1",
    reason="Skipping live RPC tests when TENSORTRACE_OFFLINE=1",
)


def test_live_finney_head_subnets_and_sn1_analysis():
    client = SubtensorClient(network="finney", timeout=20.0)
    head = client.get_chain_head()
    assert head.mode == "LIVE RPC"
    assert head.block_number > 9_000_000
    assert head.block_hash.startswith("0x") and len(head.block_hash) == 66

    subnets = client.get_all_dynamic_subnets()
    assert len(subnets) >= 50

    sn1 = client.get_dynamic_subnet(1)
    hp1 = client.get_subnet_hyperparams(1)
    neurons1 = client.get_neurons(1, lite=False)
    assert sn1 is not None and sn1.netuid == 1
    assert hp1 is not None and hp1.tempo > 0
    assert len(neurons1) > 0

    report = analyze_subnet(head, sn1, hp1, neurons1)
    assert 0 <= report.health_score <= 100
    assert report.validator_count > 0

    # Pre-flight debug check on live SN1
    diag = diagnose_weight_tx(
        netuid=1,
        block_number=head.block_number,
        hyperparams=hp1,
        neurons=neurons1,
        action="set_weights",
    )
    assert diag.status in ("PASS", "WILL_FAIL", "WARNING")


def test_live_testnet_head_and_blocks():
    client = SubtensorClient(network="testnet", timeout=20.0)
    head = client.get_chain_head()
    assert head.mode == "LIVE RPC"
    assert head.block_number > 1_000_000
    assert head.block_hash.startswith("0x")

    exts = client.get_recent_extrinsics(num_blocks=2, start_block=head.block_number)
    assert len(exts) >= 2
