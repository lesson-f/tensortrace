"""Command-line interface for TensorTrace."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analyzer import analyze_subnet
from .debugger import diagnose_weight_tx
from .rpc import capture_live_snapshot, create_client, resolve_snapshot_path
from .server import run_server


def _print_header(head: dict, fallback_note: str | None = None) -> None:
    print("=" * 84)
    print(
        f" TensorTrace v{__version__} | {head['mode']} | {head['network'].upper()} "
        f"| Block #{head['block_number']:,} (spec v{head['spec_version']})"
    )
    print(f" Hash: {head['block_hash']}  |  UTC: {head['captured_at_utc']}")
    print(f" Endpoint: {head['endpoint']}")
    if fallback_note:
        print(f" [!] {fallback_note}")
    print("=" * 84)


def _cmd_overview(args: argparse.Namespace) -> int:
    client, note = create_client(
        network=args.network,
        endpoint=args.endpoint,
        snapshot_path=args.snapshot,
        fallback_to_snapshot=not args.no_fallback,
    )
    head = client.get_chain_head()
    subnets = client.get_all_dynamic_subnets()
    subnets_sorted = sorted(subnets, key=lambda s: -s.tao_in_rao)
    shown = subnets_sorted[: args.top]

    if args.json:
        print(
            json.dumps(
                {
                    "head": head.to_dict(),
                    "fallback_note": note,
                    "total_subnets": len(subnets),
                    "subnets": [s.to_dict() for s in shown],
                },
                indent=2,
            )
        )
        return 0

    _print_header(head.to_dict(), note)
    total_tao = sum(s.tao_in for s in subnets)
    print(f"Active Subnets: {len(subnets)} | Total TAO Pool Reserve: {total_tao:,.2f} TAO\n")
    print(
        f"{'SN':>4}  {'Name':<20}  {'Sym':<5}  {'TAO Pool':>13}  {'Alpha Spot':>11}  "
        f"{'TAO/blk':>10}  {'Tempo':>5}  {'NextEp':>6}"
    )
    print("-" * 84)
    for s in shown:
        name = (s.name[:18] + "..") if len(s.name) > 20 else s.name
        sym = s.symbol[:5]
        print(
            f"{s.netuid:>4}  {name:<20}  {sym:<5}  {s.tao_in:>13,.2f}  "
            f"{s.spot_price_tao:>11.6f}  {s.tao_emission_per_block:>10.5f}  "
            f"{s.tempo:>5}  {s.blocks_until_next_epoch:>6}"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    client, note = create_client(
        network=args.network,
        endpoint=args.endpoint,
        snapshot_path=args.snapshot,
        fallback_to_snapshot=not args.no_fallback,
    )
    head = client.get_chain_head()
    subnet = client.get_dynamic_subnet(args.netuid)
    hp = client.get_subnet_hyperparams(args.netuid)
    neurons = client.get_neurons(args.netuid, lite=False)
    report = analyze_subnet(head, subnet, hp, neurons)

    if args.json:
        out = report.to_dict()
        out["fallback_note"] = note
        print(json.dumps(out, indent=2))
        return 0

    _print_header(head.to_dict(), note)
    sn_name = subnet.name if subnet else f"Subnet {args.netuid}"
    unit = report.stake_unit
    equiv_note = (
        f" (~{report.total_stake_tao_equiv:,.1f} τ spot)"
        if unit == "α" and report.total_stake_tao_equiv > 0
        else ""
    )
    print(
        f"SUBNET {args.netuid} ({sn_name})  |  HEALTH SCORE: {report.health_score}/100 "
        f"(Grade {report.risk_grade})"
    )
    print(
        f"Neurons: {report.total_neurons} ({report.active_neurons} active) | "
        f"Validators: {report.validator_count} | Miners: {report.miner_count} | "
        f"Total Stake: {report.total_stake_tao:,.2f} {unit}{equiv_note}"
    )
    print(
        f"Decentralization: Nakamoto-33={report.nakamoto_33}, Nakamoto-51={report.nakamoto_51}, "
        f"HHI={report.stake_hhi:.4f}, Gini={report.stake_gini:.4f}, Top-3={report.top3_stake_share*100:.1f}%"
    )
    print(
        f"Validator Liveness: Stale={report.stale_validator_count}/{report.validator_count}, "
        f"Median Lag={report.median_validator_lag_blocks} blks, Max Lag={report.max_validator_lag_blocks} blks"
    )
    if hp:
        print(
            f"Hyperparams: tempo={hp.tempo}, rate_limit={hp.weights_rate_limit}, "
            f"commit_reveal={hp.commit_reveal_weights_enabled} (period={hp.commit_reveal_period}), "
            f"liquid_alpha={hp.liquid_alpha_enabled}, weights_ver={hp.weights_version}, yuma_v={hp.yuma_version}"
        )

    print("\n--- DIAGNOSTIC FINDINGS ---")
    for f in report.findings:
        print(f"  [{f.severity:<8}] {f.title} ({f.metric_value})")
        print(f"             {f.summary}")
        print(f"             Fix: {f.remediation}")

    if report.weight_copy_pairs:
        print("\n--- WEIGHT-COPYING / HIGH-SIMILARITY PAIRS (DE-BURNED MINER VECTORS) ---")
        for p in report.weight_copy_pairs[:8]:
            tag = "EXACT" if p.exact_match else "MIRROR"
            print(
                f"  UID {p.uid_a:>3} <-> UID {p.uid_b:<3} [{tag:<6}] | cos={p.cosine_similarity:.4f} "
                f"| jaccard={p.jaccard_overlap:.2f} | shared={p.shared_targets} "
                f"| stakes=({p.stake_a_tao:,.0f}, {p.stake_b_tao:,.0f} {unit})"
            )

    print("\n--- TOP VALIDATORS ---")
    stake_hdr = f"Stake ({unit})"
    print(f"{'UID':>4}  {'Hotkey':<16}  {stake_hdr:>13}  {'Share':>6}  {'VTrust':>7}  {'Lag':>6}  {'Wts':>4}  {'Status'}")
    for v in report.validators[:10]:
        print(
            f"{v['uid']:>4}  {v['hotkey'][:14]+'..':<16}  {v['stake_tao']:>13,.2f}  "
            f"{v['stake_share']*100:>5.1f}%  {v['validator_trust']:>7.4f}  "
            f"{v['lag_blocks']:>6}  {v['weight_targets']:>4}  {v['status']}"
        )
    return 0


def _cmd_blocks(args: argparse.Namespace) -> int:
    client, note = create_client(
        network=args.network,
        endpoint=args.endpoint,
        snapshot_path=args.snapshot,
        fallback_to_snapshot=not args.no_fallback,
    )
    head = client.get_chain_head()
    exts = client.get_recent_extrinsics(
        num_blocks=args.count,
        start_block=head.block_number,
        netuid_filter=args.netuid,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "head": head.to_dict(),
                    "fallback_note": note,
                    "extrinsics": [e.to_dict() for e in exts],
                },
                indent=2,
            )
        )
        return 0

    _print_header(head.to_dict(), note)
    print(f"Scanned {args.count} block(s) | Decoded {len(exts)} extrinsic(s)\n")
    print(f"{'Block':>9}  {'Idx':>3}  {'Sgn':>3}  {'Pallet.Call':<38}  {'SN':>4}  {'Signer':<14}  Details")
    print("-" * 96)
    for e in exts:
        if args.subtensor_only and e.pallet_name != "SubtensorModule":
            continue
        call_str = f"{e.pallet_name}.{e.call_name}"
        if len(call_str) > 38:
            call_str = call_str[:36] + ".."
        sn_str = str(e.netuid) if e.netuid is not None else "-"
        signer = (e.signer[:12] + "..") if e.signer else "-"
        det = json.dumps(e.details) if e.details else ""
        print(
            f"{e.block_number:>9}  {e.extrinsic_index:>3}  {'Y' if e.signed else 'N':>3}  "
            f"{call_str:<38}  {sn_str:>4}  {signer:<14}  {det[:40]}"
        )
    return 0


def _cmd_debug_tx(args: argparse.Namespace) -> int:
    client, note = create_client(
        network=args.network,
        endpoint=args.endpoint,
        snapshot_path=args.snapshot,
        fallback_to_snapshot=not args.no_fallback,
    )
    head = client.get_chain_head()
    hp = client.get_subnet_hyperparams(args.netuid)
    neurons = client.get_neurons(args.netuid, lite=True)
    diag = diagnose_weight_tx(
        netuid=args.netuid,
        block_number=head.block_number,
        hyperparams=hp,
        neurons=neurons,
        action=args.action,
        uid=args.uid,
        hotkey=args.hotkey,
        version_key=args.version_key,
        weight_count=args.weight_count,
        max_weight_u16=args.max_weight,
        error_text=args.error,
    )
    if args.json:
        out = diag.to_dict()
        out["head"] = head.to_dict()
        out["fallback_note"] = note
        print(json.dumps(out, indent=2))
        return 0

    _print_header(head.to_dict(), note)
    print(f"WEIGHT-TX PRE-FLIGHT & DEBUGGER | SN{args.netuid} | Action: {diag.action} | Status: {diag.status}")
    if diag.blocks_to_wait > 0:
        print(f"Rate-Limit Countdown: wait {diag.blocks_to_wait} blocks (~{diag.blocks_to_wait*12}s) until block #{diag.next_allowed_block}")
    print("\n--- CHECKLIST ---")
    for c in diag.checks:
        icon = "PASS" if c["passed"] else "FAIL"
        print(f"  [{icon}] {c['check']:<26} {c['detail']}")
    if diag.remediations:
        print("\n--- RECOMMENDED FIXES ---")
        for i, rem in enumerate(diag.remediations, start=1):
            print(f"  {i}. {rem}")
    if diag.suggested_cli:
        print(f"\nSuggested SDK Call:\n  {diag.suggested_cli}")
    return 0


def _cmd_snapshot(args: argparse.Namespace) -> int:
    netuids = [int(x.strip()) for x in args.netuids.split(",") if x.strip()]
    out_path = Path(args.output) if args.output else resolve_snapshot_path(args.network)
    payload = capture_live_snapshot(
        network=args.network,
        netuids=netuids,
        output_path=out_path,
        recent_blocks=args.blocks,
        endpoint=args.endpoint,
    )
    head = payload["head"]
    print(
        f"Captured verified snapshot -> {out_path}\n"
        f"  Network: {head['network']} | Block #{head['block_number']} | Hash: {head['block_hash']}\n"
        f"  Dynamic subnets: {len(payload['dynamic_subnets'])} | Detailed netuids: {list(payload['neurons'].keys())}\n"
        f"  Recent extrinsics: {len(payload['recent_extrinsics'])}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    run_server(
        host=args.host,
        port=args.port,
        network=args.network,
        endpoint=args.endpoint,
        snapshot_path=args.snapshot,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tensortrace",
        description="TensorTrace: Live Bittensor Subnet Consensus, Weight-Anomaly & Emission Debugger",
    )
    parser.add_argument("--version", action="version", version=f"tensortrace {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--network",
            default="finney",
            help="Network: finney, testnet, archive, snapshot, snapshot-testnet, or https:// RPC URL",
        )
        p.add_argument("--endpoint", default=None, help="Explicit Substrate JSON-RPC endpoint URL")
        p.add_argument("--snapshot", default=None, help="Path to a verified snapshot JSON file")
        p.add_argument("--no-fallback", action="store_true", help="Fail instead of falling back to snapshot on RPC error")
        p.add_argument("--json", action="store_true", help="Output structured JSON")

    p_ov = sub.add_parser("overview", help="Show live chain head & ranked Bittensor subnets")
    add_common(p_ov)
    p_ov.add_argument("--top", type=int, default=20, help="Number of subnets to display (default: 20)")
    p_ov.set_defaults(func=_cmd_overview)

    p_in = sub.add_parser("inspect", help="Deep consensus, decentralization & weight-anomaly audit for a subnet")
    p_in.add_argument("netuid", type=int, help="Target subnet netuid (e.g., 1, 3, 4, 8, 18)")
    add_common(p_in)
    p_in.set_defaults(func=_cmd_inspect)

    p_bl = sub.add_parser("blocks", help="Decode recent Finney/Testnet block extrinsics")
    add_common(p_bl)
    p_bl.add_argument("--count", type=int, default=5, help="Number of recent blocks to scan (default: 5)")
    p_bl.add_argument("--netuid", type=int, default=None, help="Filter extrinsics by target netuid")
    p_bl.add_argument("--subtensor-only", action="store_true", help="Show only SubtensorModule extrinsics")
    p_bl.set_defaults(func=_cmd_blocks)

    p_dbg = sub.add_parser("debug-tx", help="Pre-flight validator weight-update simulator & failure debugger")
    p_dbg.add_argument("netuid", type=int, help="Target subnet netuid")
    p_dbg.add_argument("--action", default="set_weights", help="set_weights | commit_weights | reveal_weights | serve_axon")
    p_dbg.add_argument("--uid", type=int, default=None, help="Validator UID to validate against live metagraph")
    p_dbg.add_argument("--hotkey", default=None, help="Validator SS58 hotkey to validate")
    p_dbg.add_argument("--version-key", type=int, default=None, help="Submitted weights version_key")
    p_dbg.add_argument("--weight-count", type=int, default=None, help="Number of UIDs in weight vector")
    p_dbg.add_argument("--max-weight", type=int, default=None, help="Maximum single u16 weight value (0..65535)")
    p_dbg.add_argument("--error", default=None, help="Raw SubtensorModule error name/message to decode")
    add_common(p_dbg)
    p_dbg.set_defaults(func=_cmd_debug_tx)

    p_snap = sub.add_parser("snapshot", help="Capture a verified live chain snapshot to JSON")
    p_snap.add_argument("--network", default="finney", help="finney or testnet")
    p_snap.add_argument("--endpoint", default=None, help="Custom RPC endpoint")
    p_snap.add_argument("--netuids", default="1,4,8,18,19", help="Comma-separated netuids to capture full metagraphs")
    p_snap.add_argument("--blocks", type=int, default=5, help="Recent blocks to include")
    p_snap.add_argument("--output", default=None, help="Output JSON path")
    p_snap.set_defaults(func=_cmd_snapshot)

    p_srv = sub.add_parser("serve", help="Launch the interactive TensorTrace Web Explorer")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_srv.add_argument("--network", default="finney", help="Default network: finney | testnet | snapshot | snapshot-testnet")
    p_srv.add_argument("--endpoint", default=None, help="Custom RPC endpoint")
    p_srv.add_argument("--snapshot", default=None, help="Explicit snapshot JSON path")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
