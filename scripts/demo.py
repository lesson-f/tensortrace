#!/usr/bin/env python3
"""Automated end-to-end walkthrough demo for TensorTrace.

Usage:
  python scripts/demo.py                 # Live Finney Mainnet (auto-falls back to snapshot if offline)
  python scripts/demo.py --network snapshot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tensortrace.cli import main as cli_main  # noqa: E402


def run_demo(network: str, netuid: int) -> int:
    steps = [
        ("1. Network Overview (Top 10 Subnets)", ["overview", "--network", network, "--top", "10"]),
        (f"2. Deep Consensus & Weight-Anomaly Audit (SN{netuid})", ["inspect", str(netuid), "--network", network]),
        (f"3. Weight-Update Pre-Flight Failure Debugger (SN{netuid})", [
            "debug-tx", str(netuid), "--network", network,
            "--action", "set_weights", "--version-key", "0", "--weight-count", "1",
        ]),
        ("4. Live Block Extrinsic Decoder (Last 3 Blocks)", ["blocks", "--network", network, "--count", "3"]),
    ]
    for title, argv in steps:
        print(f"\n>>> {title}\n")
        rc = cli_main(argv)
        if rc != 0:
            return rc
    print("\n>>> Demo complete! Launch the interactive dashboard anytime with:")
    print(f"    python -m tensortrace serve --network {network} --port 8765")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="TensorTrace Automated Demo")
    p.add_argument("--network", default="finney", help="finney | testnet | snapshot")
    p.add_argument("--netuid", type=int, default=1, help="Subnet to inspect")
    args = p.parse_args()
    raise SystemExit(run_demo(args.network, args.netuid))
