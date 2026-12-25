"""Zero-dependency Subtensor JSON-RPC client & verified snapshot loader.

Supports:
- Live Bittensor Finney Mainnet (`https://entrypoint-finney.opentensor.ai:443`)
- Live Bittensor Testnet (`https://test.finney.opentensor.ai:443`)
- Live Bittensor Archive (`https://archive.chain.opentensor.ai:443`)
- Custom HTTP(S) Substrate JSON-RPC endpoint
- Bundled verified live snapshots (explicitly labeled `VERIFIED SNAPSHOT` mode)
"""

from __future__ import annotations

import ipaddress
import json
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .models import (
    BlockExtrinsic,
    ChainHead,
    DynamicSubnet,
    NeuronMetrics,
    SubnetHyperparams,
)
from .scale import (
    decode_all_dynamic_info,
    decode_block_extrinsic,
    decode_dynamic_info,
    decode_neurons,
    decode_subnet_hyperparams,
)

NETWORK_ENDPOINTS: dict[str, str] = {
    "finney": "https://entrypoint-finney.opentensor.ai:443",
    "mainnet": "https://entrypoint-finney.opentensor.ai:443",
    "testnet": "https://test.finney.opentensor.ai:443",
    "test": "https://test.finney.opentensor.ai:443",
    "archive": "https://archive.chain.opentensor.ai:443",
}

DEFAULT_SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "snapshots"


class SubtensorRPCError(RuntimeError):
    """Raised when a Subtensor JSON-RPC call fails."""


def validate_rpc_endpoint(url: str, allow_private: bool = True) -> str:
    """Validate an HTTP(S) JSON-RPC endpoint URL, optionally blocking private/loopback SSRF targets."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid RPC endpoint URL '{url}': must be an http:// or https:// URL.")
    if not allow_private:
        host = parsed.hostname.lower()
        if host in ("localhost", "localhost.localdomain") or host.endswith(".internal"):
            raise ValueError(f"Blocked non-public RPC host '{host}'.")
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise ValueError(f"Cannot resolve RPC host '{host}': {exc}") from exc
        for info in infos:
            addr_str = info[4][0].split("%", 1)[0]
            ip = ipaddress.ip_address(addr_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                raise ValueError(f"Blocked non-public RPC address '{ip}' for host '{host}'.")
    return cleaned


class SubtensorClient:
    """Direct HTTP JSON-RPC client for Bittensor Subtensor with SCALE decoding."""

    def __init__(
        self,
        network: str = "finney",
        endpoint: str | None = None,
        timeout: float = 20.0,
        retries: int = 2,
        allow_private_endpoint: bool = True,
    ) -> None:
        raw_network = network.strip()
        net_lower = raw_network.lower()
        if endpoint:
            self.endpoint = validate_rpc_endpoint(endpoint, allow_private=allow_private_endpoint)
            self.network = net_lower
        elif net_lower in NETWORK_ENDPOINTS:
            self.endpoint = NETWORK_ENDPOINTS[net_lower]
            self.network = net_lower
        elif net_lower.startswith(("http://", "https://")):
            # Preserve path/query case in custom RPC URLs (e.g. API key paths)
            self.endpoint = validate_rpc_endpoint(raw_network, allow_private=allow_private_endpoint)
            self.network = "custom"
        else:
            raise ValueError(
                f"Unknown network '{network}'. Use finney, testnet, archive, snapshot, or an https:// RPC URL."
            )
        self.timeout = timeout
        self.retries = retries
        self._req_id = 0

    def call(self, method: str, params: list[Any] | None = None) -> Any:
        """Execute a raw Substrate JSON-RPC 2.0 call with retries."""
        self._req_id += 1
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": method,
                "params": params or [],
            }
        ).encode("utf-8")

        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(
                    self.endpoint,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": "TensorTrace/0.1.0",
                    },
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                if "error" in body and body["error"] is not None:
                    raise SubtensorRPCError(f"RPC error in {method}: {body['error']}")
                return body.get("result")
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt < self.retries:
                    time.sleep(0.4 * (attempt + 1))
        raise SubtensorRPCError(f"Failed RPC {method} on {self.endpoint}: {last_exc}")

    def get_chain_head(self) -> ChainHead:
        chain_name = str(self.call("system_chain") or "Bittensor")
        header = self.call("chain_getHeader")
        block_number = int(header["number"], 16)
        block_hash = str(self.call("chain_getBlockHash", [block_number]))
        rv = self.call("state_getRuntimeVersion") or {}
        return ChainHead(
            network=self.network,
            endpoint=self.endpoint,
            mode="LIVE RPC",
            chain_name=chain_name,
            spec_name=str(rv.get("specName", "node-subtensor")),
            spec_version=int(rv.get("specVersion", 0)),
            block_number=block_number,
            block_hash=block_hash,
            captured_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    def get_all_dynamic_subnets(self) -> list[DynamicSubnet]:
        raw = self.call("subnetInfo_getAllDynamicInfo", [])
        if not raw:
            return []
        return decode_all_dynamic_info(raw)

    def get_dynamic_subnet(self, netuid: int) -> DynamicSubnet | None:
        raw = self.call("subnetInfo_getDynamicInfo", [netuid])
        if not raw:
            return None
        return decode_dynamic_info(raw)

    def get_subnet_hyperparams(self, netuid: int) -> SubnetHyperparams | None:
        try:
            raw = self.call("subnetInfo_getSubnetHyperparamsV2", [netuid])
            if raw:
                return decode_subnet_hyperparams(raw, netuid=netuid, v2=True)
        except SubtensorRPCError:
            pass
        raw = self.call("subnetInfo_getSubnetHyperparams", [netuid])
        if not raw:
            return None
        return decode_subnet_hyperparams(raw, netuid=netuid, v2=False)

    def get_neurons(self, netuid: int, lite: bool = False) -> list[NeuronMetrics]:
        method = "neuronInfo_getNeuronsLite" if lite else "neuronInfo_getNeurons"
        raw = self.call(method, [netuid])
        if not raw:
            return []
        return decode_neurons(raw, lite=lite)

    def get_recent_extrinsics(
        self,
        num_blocks: int = 5,
        start_block: int | None = None,
        netuid_filter: int | None = None,
    ) -> list[BlockExtrinsic]:
        if start_block is None:
            header = self.call("chain_getHeader")
            start_block = int(header["number"], 16)

        extrinsics: list[BlockExtrinsic] = []
        for offset in range(max(1, num_blocks)):
            blk_num = max(0, start_block - offset)
            blk_hash = self.call("chain_getBlockHash", [blk_num])
            if not blk_hash:
                continue
            blk_resp = self.call("chain_getBlock", [blk_hash])
            if not blk_resp or "block" not in blk_resp:
                continue
            raw_exts = blk_resp["block"].get("extrinsics", [])
            for idx, hex_ext in enumerate(raw_exts):
                parsed = decode_block_extrinsic(hex_ext, blk_num, blk_hash, idx)
                if netuid_filter is not None and parsed.netuid != netuid_filter:
                    continue
                extrinsics.append(parsed)
        return extrinsics


class SnapshotClient:
    """Offline deterministic reader backed by verified live chain snapshots."""

    def __init__(self, snapshot_path: str | Path) -> None:
        self.snapshot_path = Path(snapshot_path)
        if not self.snapshot_path.exists():
            raise FileNotFoundError(f"Snapshot file not found: {self.snapshot_path}")
        with self.snapshot_path.open("r", encoding="utf-8") as fh:
            self._data: dict[str, Any] = json.load(fh)
        self.network = str(self._data.get("head", {}).get("network", "finney"))
        self.endpoint = f"snapshot://{self.snapshot_path.name}"

    def get_chain_head(self) -> ChainHead:
        h = dict(self._data["head"])
        h["mode"] = "VERIFIED SNAPSHOT"
        h["endpoint"] = self.endpoint
        return ChainHead(**h)

    def get_all_dynamic_subnets(self) -> list[DynamicSubnet]:
        out: list[DynamicSubnet] = []
        for item in self._data.get("dynamic_subnets", []):
            fields = {k: v for k, v in item.items() if k in DynamicSubnet.__dataclass_fields__}
            out.append(DynamicSubnet(**fields))
        return out

    def get_dynamic_subnet(self, netuid: int) -> DynamicSubnet | None:
        for s in self.get_all_dynamic_subnets():
            if s.netuid == netuid:
                return s
        return None

    def get_subnet_hyperparams(self, netuid: int) -> SubnetHyperparams | None:
        raw = self._data.get("hyperparams", {}).get(str(netuid))
        if not raw:
            return None
        fields = {k: v for k, v in raw.items() if k in SubnetHyperparams.__dataclass_fields__}
        return SubnetHyperparams(**fields)

    def get_neurons(self, netuid: int, lite: bool = False) -> list[NeuronMetrics]:
        raw_list = self._data.get("neurons", {}).get(str(netuid), [])
        out: list[NeuronMetrics] = []
        for item in raw_list:
            weights = [tuple(pair) for pair in item.get("weights", [])] if not lite else []
            bonds = [tuple(pair) for pair in item.get("bonds", [])] if not lite else []
            out.append(
                NeuronMetrics(
                    uid=item["uid"],
                    netuid=item["netuid"],
                    hotkey=item["hotkey"],
                    coldkey=item["coldkey"],
                    active=item["active"],
                    validator_permit=item["validator_permit"],
                    stake_rao=item["stake_rao"],
                    rank=item["rank"],
                    emission_rao=item["emission_rao"],
                    incentive=item["incentive"],
                    consensus=item["consensus"],
                    trust=item["trust"],
                    validator_trust=item["validator_trust"],
                    dividends=item["dividends"],
                    last_update=item["last_update"],
                    pruning_score=item["pruning_score"],
                    axon_ip=item.get("axon_ip", "0.0.0.0"),
                    axon_port=item.get("axon_port", 0),
                    axon_version=item.get("axon_version", 0),
                    weights=weights,
                    bonds=bonds,
                )
            )
        return out

    def get_recent_extrinsics(
        self,
        num_blocks: int = 5,
        start_block: int | None = None,
        netuid_filter: int | None = None,
    ) -> list[BlockExtrinsic]:
        out: list[BlockExtrinsic] = []
        for item in self._data.get("recent_extrinsics", []):
            ex = BlockExtrinsic(**item)
            if netuid_filter is not None and ex.netuid != netuid_filter:
                continue
            out.append(ex)
        return out

    def available_detailed_netuids(self) -> list[int]:
        return sorted(int(k) for k in self._data.get("neurons", {}).keys())


def resolve_snapshot_path(network: str = "finney") -> Path:
    """Locate bundled verified live snapshot for finney or testnet."""
    net = network.lower()
    if net in ("testnet", "test", "snapshot-testnet"):
        return DEFAULT_SNAPSHOT_DIR / "testnet_live_snapshot.json"
    return DEFAULT_SNAPSHOT_DIR / "finney_live_snapshot.json"


def create_client(
    network: str = "finney",
    endpoint: str | None = None,
    snapshot_path: str | Path | None = None,
    fallback_to_snapshot: bool = True,
) -> tuple[SubtensorClient | SnapshotClient, str | None]:
    """Create a live RPC client or verified snapshot client.

    Returns (client, fallback_reason).
    """
    if snapshot_path:
        return SnapshotClient(snapshot_path), None
    if network.lower() in ("snapshot", "snapshot-finney", "snapshot-testnet"):
        path = resolve_snapshot_path("testnet" if "testnet" in network.lower() else "finney")
        return SnapshotClient(path), None

    client = SubtensorClient(network=network, endpoint=endpoint)
    if not fallback_to_snapshot:
        return client, None
    try:
        # Lightweight probe to verify live RPC reachability
        client.call("chain_getHeader")
        return client, None
    except SubtensorRPCError as exc:
        snap = resolve_snapshot_path(network)
        if snap.exists():
            return SnapshotClient(snap), f"Live RPC unreachable ({exc}); fell back to verified snapshot."
        raise


def capture_live_snapshot(
    network: str,
    netuids: list[int],
    output_path: str | Path,
    recent_blocks: int = 5,
    endpoint: str | None = None,
) -> dict[str, Any]:
    """Capture a verified real-chain snapshot from Finney or Testnet RPC to JSON."""
    client = SubtensorClient(network=network, endpoint=endpoint)
    head = client.get_chain_head()
    dynamic_subnets = client.get_all_dynamic_subnets()

    hyperparams_map: dict[str, Any] = {}
    neurons_map: dict[str, list[dict[str, Any]]] = {}
    for netuid in netuids:
        hp = client.get_subnet_hyperparams(netuid)
        if hp:
            hyperparams_map[str(netuid)] = hp.to_dict()
        neurons = client.get_neurons(netuid, lite=False)
        if neurons:
            neurons_map[str(netuid)] = [n.to_dict(include_vectors=True) for n in neurons]

    extrinsics = client.get_recent_extrinsics(
        num_blocks=recent_blocks, start_block=head.block_number
    )
    payload = {
        "schema_version": "1.0",
        "head": head.to_dict(),
        "dynamic_subnets": [s.to_dict() for s in dynamic_subnets],
        "hyperparams": hyperparams_map,
        "neurons": neurons_map,
        "recent_extrinsics": [e.to_dict() for e in extrinsics],
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload
